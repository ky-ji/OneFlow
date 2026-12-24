// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (c) 2026 OneFlow Authors.
#include <torch/extension.h>
#include <vector>
#include <unordered_map>
#include <unordered_set>

namespace py = pybind11;

// The optional watcher uses a separate C++ type and extension name so both
// implementations can coexist in one diagnostic process without RTTI clashes.
#ifdef ONEFLOW_DICT_WATCH
#define NativeMetadataGuard WatchedNativeMetadataGuard
#endif

static PyObject* type_dictionary(PyTypeObject* type) {
#if PY_VERSION_HEX >= 0x030C0000
    return PyType_GetDict(type);
#else
    return type->tp_dict;
#endif
}

static uint64_t dictionary_revision(py::handle value) {
    // These CPython versions expose a mutation tag in their build headers.
    // Other runtimes keep the full ordered check. Tensor metadata is always
    // inspected, even when the containing dictionaries have not changed.
#if PY_VERSION_HEX >= 0x030A0000 && PY_VERSION_HEX < 0x030D0000 && !defined(PYPY_VERSION)
    if (PyDict_CheckExact(value.ptr()))
        return reinterpret_cast<PyDictObject*>(value.ptr())->ma_version_tag;
#endif
    return 0;
}

struct MappingSnapshot {
    py::dict mapping;
    std::vector<std::pair<py::object, py::object>> entries;
    mutable uint64_t revision;
    explicit MappingSnapshot(py::dict value) : mapping(std::move(value)) {
        for (auto item : mapping)
            entries.emplace_back(py::reinterpret_borrow<py::object>(item.first),
                                 py::reinterpret_borrow<py::object>(item.second));
        revision = dictionary_revision(mapping);
    }
    bool changed(py::handle value) const {
        if (!mapping.is(value) || static_cast<size_t>(PyDict_Size(mapping.ptr())) != entries.size())
            return true;
        uint64_t current_revision = dictionary_revision(mapping);
        if (current_revision && current_revision == revision) return false;
        size_t index = 0;
        Py_ssize_t position = 0;
        PyObject *key, *item;
        while (PyDict_Next(mapping.ptr(), &position, &key, &item)) {
            const auto& saved = entries[index++];
            if (key != saved.first.ptr()) {
                int equal = PyObject_RichCompareBool(key, saved.first.ptr(), Py_EQ);
                if (equal < 0) throw py::error_already_set();
                if (!equal) return true;
            }
            if (item != saved.second.ptr()) return true;
        }
        revision = current_revision;
        return false;
    }
};

struct ModuleSnapshot {
    py::object module;
    PyTypeObject* module_type;
    py::object hierarchy;
    py::dict attributes;
    PyObject** attribute_location;
    MappingSnapshot children, parameters, buffers;
    mutable uint64_t revision = 0;
    py::str training_key{"training"}, children_key{"_modules"},
            parameters_key{"_parameters"}, buffers_key{"_buffers"};
    explicit ModuleSnapshot(py::object value)
        : module(std::move(value)), module_type(Py_TYPE(module.ptr())),
          hierarchy(py::reinterpret_borrow<py::object>(module_type->tp_mro)),
          attributes(module.attr("__dict__")),
          attribute_location(_PyObject_GetDictPtr(module.ptr())),
          children(attributes["_modules"]), parameters(attributes["_parameters"]),
          buffers(attributes["_buffers"]) {}
    bool type_changed() const {
        auto* current=Py_TYPE(module.ptr());
        return current!=module_type || current->tp_mro!=hierarchy.ptr();
    }
    bool changed() const {
        py::object current = py::reinterpret_steal<py::object>(PyObject_GenericGetDict(module.ptr(), nullptr));
        if (!current) throw py::error_already_set();
        if (!attributes.is(current)) return true;
        uint64_t current_revision = dictionary_revision(attributes);
        if (current_revision && current_revision == revision)
            return children.changed(children.mapping) || parameters.changed(parameters.mapping) ||
                   buffers.changed(buffers.mapping);
        auto training = PyDict_GetItemWithError(attributes.ptr(), training_key.ptr());
        auto child_map = PyDict_GetItemWithError(attributes.ptr(), children_key.ptr());
        auto parameter_map = PyDict_GetItemWithError(attributes.ptr(), parameters_key.ptr());
        auto buffer_map = PyDict_GetItemWithError(attributes.ptr(), buffers_key.ptr());
        if (!training || !child_map || !parameter_map || !buffer_map) return true;
        bool modified = PyObject_IsTrue(training) != 0 || children.changed(child_map) ||
                        parameters.changed(parameter_map) || buffers.changed(buffer_map);
        // Only False is immutable. A custom false-valued training flag may
        // change its truth value without changing the module dictionary.
        if (!modified) revision = training == Py_False ? current_revision : 0;
        return modified;
    }
};

struct ScalarSnapshot {
    py::object module, value;
    py::str key;
    explicit ScalarSnapshot(const py::tuple& setting)
        : module(setting[0]), value(setting[2]), key(setting[1]) {}
    bool changed() const {
        py::object current = py::reinterpret_steal<py::object>(PyObject_GetAttr(module.ptr(), key.ptr()));
        if (!current) {
            if (PyErr_ExceptionMatches(PyExc_AttributeError)) { PyErr_Clear(); return true; }
            throw py::error_already_set();
        }
        int equal = PyObject_RichCompareBool(current.ptr(), value.ptr(), Py_EQ);
        if (equal < 0) throw py::error_already_set();
        return !equal;
    }
};

struct Snapshot {
    at::ScalarType dtype;
    c10::Device device;
    std::vector<int64_t> sizes, strides;
    uint32_t version;
    const void* pointer;
};

class NativeMetadataGuard;
#if defined(ONEFLOW_DICT_WATCH) && PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000 && !defined(PYPY_VERSION)
struct WatchRegistry {
    int id = -1;
    std::unordered_map<PyObject*, std::unordered_set<NativeMetadataGuard*>> owners;
};
static WatchRegistry& registry() { static auto* r = new WatchRegistry(); return *r; }
static int notify_dict(PyDict_WatchEvent, PyObject*, PyObject*, PyObject*);
#endif
static bool immutable_setting(PyObject* value) {
    if (value == Py_None || PyBool_Check(value) || PyLong_CheckExact(value) ||
        PyFloat_CheckExact(value) || PyUnicode_CheckExact(value)) return true;
    if (!PyTuple_CheckExact(value)) return false;
    for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(value); ++i)
        if (!immutable_setting(PyTuple_GET_ITEM(value,i))) return false;
    return true;
}
class NativeMetadataGuard {
    struct TypeVersion {
        PyTypeObject* type;
        unsigned int version;
        PyObject* hierarchy;
    };
    std::vector<at::Tensor> tensors;
    std::vector<Snapshot> snapshots;
    std::vector<ModuleSnapshot> modules;
    std::vector<ScalarSnapshot> scalars;
    mutable bool dirty = true;
    bool watch_active = false;
    mutable uint64_t full_checks = 0, watched_checks = 0;
    std::vector<py::object> watched;
    mutable std::vector<TypeVersion> type_versions;
    mutable std::vector<py::object> mutable_training;
    mutable std::vector<size_t> mutable_scalars;
    void watch_dict(py::handle value) {
#if defined(ONEFLOW_DICT_WATCH) && PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000 && !defined(PYPY_VERSION)
        if (!watch_active) return;
        if (!PyDict_CheckExact(value.ptr())) {watch_active=false;return;}
        auto& r=registry(); auto& owners=r.owners[value.ptr()];
        if (owners.count(this)) return;
        if (PyDict_Watch(r.id,value.ptr()) < 0) throw py::error_already_set();
        owners.insert(this); watched.push_back(py::reinterpret_borrow<py::object>(value));
#endif
    }
    bool scalar_cacheable(const ScalarSnapshot& scalar) const {
        if (!immutable_setting(scalar.value.ptr())) return false;
        auto attributes=scalar.module.attr("__dict__");
        auto saved=PyDict_GetItemWithError(attributes.ptr(),scalar.key.ptr());
        if (saved != scalar.value.ptr()) return false;
        auto generic=py::module_::import("builtins").attr("object").attr("__getattribute__");
        auto actual=py::type::of(scalar.module).attr("__getattribute__");
        if (!actual.is(generic)) return false;
        auto mro=Py_TYPE(scalar.module.ptr())->tp_mro;
        for (Py_ssize_t i=0; mro && i<PyTuple_GET_SIZE(mro); ++i) {
            auto* type=reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(mro,i));
            auto descriptor=PyDict_GetItemWithError(type_dictionary(type),scalar.key.ptr());
            if (descriptor) return !PyDescr_IsData(descriptor);
        }
        return true;
    }
    void refresh_dynamic_checks() const {
        mutable_training.clear(); type_versions.clear();mutable_scalars.clear();
        for(size_t i=0;i<scalars.size();++i) if(!scalar_cacheable(scalars[i])) mutable_scalars.push_back(i);
        std::unordered_set<PyTypeObject*> seen;
        for (const auto& module : modules) {
            auto flag=PyDict_GetItemString(module.attributes.ptr(),"training");
            if (flag && flag!=Py_False) mutable_training.push_back(py::reinterpret_borrow<py::object>(flag));
            auto* type=Py_TYPE(module.module.ptr());
            auto mro=type->tp_mro;
            if (!mro || !PyTuple_Check(mro)) continue;
            for (Py_ssize_t i=0; i<PyTuple_GET_SIZE(mro); ++i) {
                auto* base=reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(mro,i));
                if (seen.insert(base).second) {
                    const_cast<NativeMetadataGuard*>(this)->watch_dict(py::handle(type_dictionary(base)));
#if defined(ONEFLOW_DICT_WATCH) && PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000 && !defined(PYPY_VERSION)
                    // A type-dictionary mutation clears the version tag. The
                    // structural scan above reads instance dictionaries, which
                    // does not repopulate that tag for container-only classes.
                    // Resolve an existing type attribute without invoking its
                    // descriptor before recording the refreshed version.
                    if (!base->tp_version_tag) {
                        py::str key("__getattribute__");
                        if (!_PyType_Lookup(base,key.ptr()) && PyErr_Occurred())
                            throw py::error_already_set();
                    }
#endif
                    type_versions.push_back({base,base->tp_version_tag,base->tp_mro});
                }
            }
        }
    }
    bool types_unchanged() const {
        for (const auto& item : type_versions)
            if (!item.version || item.type->tp_version_tag != item.version ||
                item.type->tp_mro != item.hierarchy) return false;
        return true;
    }
public:
    void notify() { dirty=true; }
    py::dict status() const {
        py::dict out;out["watch_active"]=watch_active;out["dirty"]=dirty;
        out["watched_dictionaries"]=watched.size();out["full_checks"]=full_checks;out["watched_checks"]=watched_checks;
        out["types_cacheable"]=types_unchanged();return out;
    }
    void unwatch_all() {
#if defined(ONEFLOW_DICT_WATCH) && PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000 && !defined(PYPY_VERSION)
        auto& r=registry();
        for (const auto& value : watched) {
            auto found=r.owners.find(value.ptr());if(found==r.owners.end()) continue;
            found->second.erase(this);
            if (found->second.empty()) {
                if(Py_IsInitialized() && PyDict_Unwatch(r.id,value.ptr())<0) PyErr_Clear();
                r.owners.erase(found);
            }
        }
#endif
        watched.clear();watch_active=false;
    }
    ~NativeMetadataGuard() { unwatch_all(); }
    explicit NativeMetadataGuard(std::vector<at::Tensor> values) : tensors(std::move(values)) {
        for (const auto& t : tensors)
            snapshots.push_back({t.scalar_type(), t.device(), t.sizes().vec(), t.strides().vec(),
                t.unsafeGetTensorImpl()->version_counter().current_version(), t.const_data_ptr()});
    }
    void bind_structure(const std::vector<py::object>& values, const std::vector<py::tuple>& settings) {
        unwatch_all();dirty=true;type_versions.clear();mutable_training.clear();
        mutable_scalars.clear();
        modules.clear();
        for (const auto& value : values) modules.emplace_back(value);
        scalars.clear();
        for (const auto& setting : settings) scalars.emplace_back(setting);
#if defined(ONEFLOW_DICT_WATCH) && PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000 && !defined(PYPY_VERSION)
        auto& r=registry();
        if (r.id < 0) {r.id=PyDict_AddWatcher(notify_dict);if(r.id<0) PyErr_Clear();}
        watch_active=r.id>=0;
        if (watch_active) {
            for (const auto& module : modules) {
                watch_dict(module.attributes);watch_dict(module.children.mapping);
                watch_dict(module.parameters.mapping);watch_dict(module.buffers.mapping);
            }
            refresh_dynamic_checks();
        }
#endif
    }
    bool changed() const {
        // The Python module dictionaries are inspected while holding the GIL.
        // Preserve ordering, object identities, training flags and scalar
        // settings; tensor metadata below still detects in-place/storage edits.
        if (watch_active && !dirty && types_unchanged()) {
            ++watched_checks;
            for (const auto& module : modules) {
                // CPython objects do not move. Hold the module strongly and
                // validate its class before reading its saved dictionary slot.
                // MRO identity is checked once per type above, not per module.
                if (Py_TYPE(module.module.ptr()) != module.module_type ||
                    !module.attribute_location ||
                    *module.attribute_location != module.attributes.ptr()) return true;
            }
            for (const auto& flag : mutable_training) if (PyObject_IsTrue(flag.ptr())) return true;
            for (size_t i : mutable_scalars) if (scalars[i].changed()) return true;
        } else {
            ++full_checks;
            for (const auto& module : modules)
                if ((watch_active && module.type_changed()) || module.changed()) return true;
            for (const auto& setting : scalars) if (setting.changed()) return true;
            if (watch_active) {refresh_dynamic_checks();dirty=false;}
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const auto& s = snapshots[i];
            if (t.scalar_type() != s.dtype || t.device() != s.device ||
                t.sizes() != c10::IntArrayRef(s.sizes) || t.strides() != c10::IntArrayRef(s.strides) ||
                t.unsafeGetTensorImpl()->version_counter().current_version() != s.version ||
                t.const_data_ptr() != s.pointer) return true;
        }
        return false;
    }
};

#if defined(ONEFLOW_DICT_WATCH) && PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000 && !defined(PYPY_VERSION)
static int notify_dict(PyDict_WatchEvent, PyObject* dict, PyObject*, PyObject*) {
    auto& r=registry();auto found=r.owners.find(dict);
    if(found!=r.owners.end()) for(auto* owner:found->second) owner->notify();
    return 0;
}
#endif
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<NativeMetadataGuard>(m, "NativeMetadataGuard")
        .def(pybind11::init<std::vector<at::Tensor>>())
        .def("bind_structure", &NativeMetadataGuard::bind_structure)
        .def("changed", &NativeMetadataGuard::changed)
        .def("status", &NativeMetadataGuard::status);
}
