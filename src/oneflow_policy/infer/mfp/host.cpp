// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (c) 2026 OneFlow Authors.
//
// FP32 specialization of MFP MinMaxNormalizer and 6D-rotation decoding.
// The 6D-rotation-to-axis-angle math follows the BSD-3-Clause PyTorch3D
// implementation (Copyright (c) Meta Platforms, Inc. and affiliates);
// see THIRD_PARTY_NOTICES.md and LICENSES/PyTorch3D-BSD-3-Clause.txt.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
namespace py = pybind11;

py::array_t<float> decode(py::array_t<float, py::array::c_style> values,
                         py::array_t<float, py::array::c_style> range,
                         py::array_t<float, py::array::c_style> minimum) {
    auto a=values.request(), r=range.request(), m=minimum.request();
    if (a.ndim<1 || (a.shape.back()!=10 && a.shape.back()!=20) ||
        r.size!=a.shape.back() || m.size!=a.shape.back())
        throw std::invalid_argument("Expected FP32 rot6d actions and matching min/max statistics");
    const int arms=a.shape.back()/10;
    auto shape=a.shape; shape.back()=arms*7;
    py::array_t<float> output(shape);
    auto *x=static_cast<float*>(a.ptr), *rv=static_cast<float*>(r.ptr),
         *mn=static_cast<float*>(m.ptr), *out=output.mutable_data();
    for (ssize_t i=0; i<a.size/10; ++i) {
        float v[10];
        int offset=(i%arms)*10;
        for(int j=0;j<10;++j) {
            float z=x[i*10+j];
            if (!std::isfinite(z)) throw std::invalid_argument("Nonfinite model action");
            v[j]=(((z+1.0f)/2.0f)*rv[offset+j])+mn[offset+j];
        }
        float n=std::max(std::sqrt(v[3]*v[3]+v[4]*v[4]+v[5]*v[5]),1e-12f);
        float b[3]={v[3]/n,v[4]/n,v[5]/n};
        float d=b[0]*v[6]+b[1]*v[7]+b[2]*v[8];
        float c[3]={v[6]-d*b[0],v[7]-d*b[1],v[8]-d*b[2]};
        n=std::max(std::sqrt(c[0]*c[0]+c[1]*c[1]+c[2]*c[2]),1e-12f);
        for(float &z:c) z/=n;
        float e[3]={b[1]*c[2]-b[2]*c[1],b[2]*c[0]-b[0]*c[2],b[0]*c[1]-b[1]*c[0]};
        float qabs[4]={1.0f+b[0]+c[1]+e[2],1.0f+b[0]-c[1]-e[2],1.0f-b[0]+c[1]-e[2],1.0f-b[0]-c[1]+e[2]};
        for(float &z:qabs) z=std::sqrt(std::max(z,0.0f));
        int best=std::max_element(qabs,qabs+4)-qabs;
        float cand[4][4]={{qabs[0]*qabs[0],e[1]-c[2],b[2]-e[0],c[0]-b[1]},
                        {e[1]-c[2],qabs[1]*qabs[1],c[0]+b[1],b[2]+e[0]},
                        {b[2]-e[0],c[0]+b[1],qabs[2]*qabs[2],e[1]+c[2]},
                        {c[0]-b[1],e[0]+b[2],e[1]+c[2],qabs[3]*qabs[3]}};
        float q[4], denom=2.0f*std::max(qabs[best],0.1f);
        for(int j=0;j<4;++j) q[j]=cand[best][j]/denom;
        if(q[0]<0) for(float &z:q) z=-z;
        n=std::sqrt(q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
        float half=std::atan2(n,q[0]), angle=2.0f*half;
        float factor=std::abs(angle)<1e-6f ? 0.5f-angle*angle/48.0f : std::sin(half)/angle;
        for(int j=0;j<3;++j) {out[i*7+j]=v[j]; out[i*7+3+j]=q[1+j]/factor;}
        out[i*7+6]=v[9];
        for (int j=0;j<7;++j)
            if (!std::isfinite(out[i*7+j])) throw std::invalid_argument("Nonfinite decoded action");
    }
    return output;
}
// Preserve separate FP32 operations (compiled without contraction/fast-math).
py::tuple prepare(const std::vector<py::array>& values,
             const std::vector<py::array_t<float, py::array::c_style>>& ranges,
             const std::vector<py::array_t<float, py::array::c_style>>& minima,
             const std::vector<bool>& images,
             py::array_t<float, py::array::c_style> output) {
    if(values.size()!=ranges.size() || values.size()!=minima.size() || values.size()!=images.size())
        throw std::invalid_argument("Observation metadata mismatch");
    ssize_t count=0;
    for(const auto& a:values) count+=a.size();
    if(output.ndim()!=1 || output.size()!=count || !output.writeable())
        throw std::invalid_argument("Observation output size/writeability mismatch");
    float* out=output.mutable_data();
    std::vector<bool> need_std(values.size(), false);
    std::vector<float> lows(values.size(), 0), highs(values.size(), 0);
    for(size_t k=0; k<values.size(); ++k) {
        auto a=values[k].request(), r=ranges[k].request(), m=minima[k].request();
        const bool double_input=values[k].dtype().is(py::dtype::of<double>());
        if((!double_input && !values[k].dtype().is(py::dtype::of<float>())) ||
           !(values[k].flags() & py::array::c_style) || (images[k] && double_input))
            throw std::invalid_argument("Expected contiguous FP32 images and FP32/FP64 state");
        const float* x=static_cast<const float*>(a.ptr);
        const double* x64=static_cast<const double*>(a.ptr);
        if(images[k]) {
            if(a.ndim<1 || a.shape[0]<=0 || a.size<=0)
                throw std::invalid_argument("Expected non-empty image observation tensor");
        } else if(a.ndim<1 || r.size!=a.shape.back() || m.size!=r.size)
            throw std::invalid_argument("Observation statistics mismatch");
        const float *rv=static_cast<const float*>(r.ptr), *mn=static_cast<const float*>(m.ptr);
        unsigned invalid=0;
        if(images[k]) {
            ssize_t j=0;
            float low=1.0f, high=0.0f;
#ifdef __SSE2__
            const __m128 zero=_mm_setzero_ps(), one=_mm_set1_ps(1.0f), two=_mm_set1_ps(2.0f);
            __m128 vl=one, vh=zero;
            for(; j+4<=a.size; j+=4) {
                const __m128 z=_mm_loadu_ps(x+j);
                const __m128 valid=_mm_and_ps(_mm_cmpge_ps(z,zero),_mm_cmple_ps(z,one));
                invalid |= _mm_movemask_ps(valid)^15;
                _mm_storeu_ps(out+j,_mm_sub_ps(_mm_mul_ps(z,two),one));
                vl=_mm_min_ps(vl,z); vh=_mm_max_ps(vh,z);
            }
            float lo[4], hi[4]; _mm_storeu_ps(lo,vl); _mm_storeu_ps(hi,vh);
            for(int i=0;i<4;++i) { low=std::min(low,lo[i]); high=std::max(high,hi[i]); }
#endif
            for(; j<a.size; ++j) {
                const float z=x[j];
                invalid |= !std::isfinite(z) | (z<0.0f) | (z>1.0f);
                out[j]=z*2.0f-1.0f;
                low=std::min(low,z); high=std::max(high,z);
            }
            lows[k]=low; highs[k]=high;
        } else {
            for(ssize_t j=0; j<a.size; ++j) {
                const float z=double_input ? static_cast<float>(x64[j]) : x[j];
                invalid |= double_input ? !std::isfinite(x64[j]) : !std::isfinite(z);
                out[j]=((z-mn[j%r.size])/rv[j%r.size])*2.0f-1.0f;
            }
        }
        if(invalid) throw std::invalid_argument("Invalid native observation");
        if(images[k]) {
            const ssize_t frame=a.size/a.shape[0], start=a.size-frame;
            // A witnessed difference >1e-10 makes native FP32 std strictly
            // positive for these bounded RGB arrays, far from underflow.
            // Ambiguous/constant cases still use the original NumPy reduction.
            bool varying=false;
            if(frame<=100000000) {
                for(ssize_t j=start+1; j<a.size; ++j)
                    if(std::abs(x[j]-x[start])>1e-10f) { varying=true; break; }
            }
            need_std[k]=!varying;
        }
        out+=a.size;
    }
    return py::make_tuple(need_std, lows, highs);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("decode", &decode);
    module.def("prepare", &prepare);
}
