#pragma once

#include "ggml-ext-metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdlib>
#include <cstring>

namespace sd_metal {

    inline size_t align256(size_t bytes) {
        return (bytes + 255) / 256 * 256;
    }

    inline float op_param_f32(const ggml_tensor* node, int index) {
        float value;
        std::memcpy(&value, node->op_params + index, sizeof(value));
        return value;
    }

    inline bool fusion_disabled() {
        static const bool disabled = std::getenv("GGML_METAL_FUSION_DISABLE") != nullptr;
        return disabled;
    }

    inline const ggml_tensor* storage_of(const ggml_tensor* t) {
        while (t && t->view_src)
            t = t->view_src;
        return t;
    }

    inline size_t view_offset(const ggml_tensor* t) {
        size_t offset = 0;
        while (t && t->view_src) {
            offset += t->view_offs;
            t = t->view_src;
        }
        return offset;
    }

    inline bool is_aligned_view(const ggml_tensor* t, size_t align) {
        if (!t)
            return false;
        if (view_offset(t) % align != 0)
            return false;
        if (t->data && reinterpret_cast<uintptr_t>(t->data) % align != 0)
            return false;
        return true;
    }

    inline bool bind_tensor(ggml_ext_metal_buffer_fn get_buffer,
                            const ggml_tensor* tensor,
                            ggml_ext_metal_buffer& result) {
        auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !tensor->data)
            return false;
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        return get_buffer(buffer, offset, ggml_nbytes(tensor), &result);
    }

    inline bool overlaps(const ggml_ext_metal_buffer& a,
                         size_t a_size,
                         const ggml_ext_metal_buffer& b,
                         size_t b_size) {
        auto* a_host = static_cast<char*>([(id<MTLBuffer>)a.buffer contents]);
        auto* b_host = static_cast<char*>([(id<MTLBuffer>)b.buffer contents]);
        if (a_host && b_host) {
            const auto a0 = uintptr_t(a_host + a.offset);
            const auto b0 = uintptr_t(b_host + b.offset);
            return a0 < b0 + b_size && b0 < a0 + a_size;
        }
        return a.buffer == b.buffer && a.offset < b.offset + b_size && b.offset < a.offset + a_size;
    }

    // Matches ggml's own tensor-API gating (ggml-metal-device.m):
    // - Honor GGML_METAL_TENSOR_DISABLE.
    // - Require Metal 4 GPU family (5002).
    // - By default enable only on Apple9 (M3/M4) where ggml disables its native tensor API;
    //   skip M5/M6/A19/A20 (and explicit GGML_METAL_TENSOR_ENABLE) so we do not override
    //   ggml's native tensor kernels unless force_enable_env is set.
    inline bool mpp_device_eligible(id<MTLDevice> metal, const char* force_enable_env) {
        if (!metal || std::getenv("GGML_METAL_TENSOR_DISABLE") != nullptr)
            return false;
        constexpr MTLGPUFamily kMetal4 = static_cast<MTLGPUFamily>(5002);
        constexpr MTLGPUFamily kApple9 = static_cast<MTLGPUFamily>(1009);
        if (![metal supportsFamily:kMetal4])
            return false;
        if (force_enable_env && std::getenv(force_enable_env) != nullptr)
            return true;
        if (std::getenv("GGML_METAL_TENSOR_ENABLE") != nullptr)
            return false;
        NSString* name = metal.name;
        if ([name containsString:@"M5"] || [name containsString:@"M6"] ||
            [name containsString:@"A19"] || [name containsString:@"A20"]) {
            return false;
        }
        return [metal supportsFamily:kApple9];
    }

}
