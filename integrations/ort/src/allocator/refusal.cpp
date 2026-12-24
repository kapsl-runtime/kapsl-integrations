// A refused device allocation as ONNX Runtime expects it: a C++ exception.
//
// ONNX Runtime reaches a registered allocator through `OrtAllocator::Alloc`
// and `OrtAllocator::Reserve`. Its own allocators throw when memory runs out,
// and it turns that into the error of the run that asked. A null pointer is
// not understood the same way: many kernels use it without a check.
//
// Rust cannot throw a C++ exception, so the two functions below stand in the
// allocator table in front of the Rust function that decides an allocation.
// They throw `std::bad_alloc` when it returns null. Rust has returned by then,
// so the exception passes through C++ frames only.
//
// Built by build.rs for the packs that report a refusal this way.

#include <cstddef>
#include <cstdint>
#include <new>

#if defined(_WIN32)
#define KAPSL_ORT_CALL __stdcall
#else
#define KAPSL_ORT_CALL
#endif

namespace {

// `OrtAllocator` of the ONNX Runtime C API, version 22: a version number and
// four functions. Only its size matters here. allocator.rs checks the size of
// the real type against this one.
struct OrtAllocatorTable {
    std::uint32_t version;
    void (*functions[4])();
};

// `RefusableOrtAllocator` in allocator.rs.
struct RefusableOrtAllocator {
    OrtAllocatorTable table;
    // Returns null to refuse. Never unwinds.
    void* (KAPSL_ORT_CALL* allocate)(void* self, std::size_t size);
};

static_assert(sizeof(OrtAllocatorTable) == 5 * sizeof(void*),
              "OrtAllocator is a version number and four functions");
static_assert(offsetof(RefusableOrtAllocator, allocate) == 5 * sizeof(void*),
              "the deciding function follows the OrtAllocator table");

void* allocate_or_throw(void* self, std::size_t size) {
    void* pointer = static_cast<RefusableOrtAllocator*>(self)->allocate(self, size);
    if (pointer == nullptr && size != 0) {
        throw std::bad_alloc();
    }
    return pointer;
}

}  // namespace

extern "C" {

// For `OrtAllocator::Alloc`.
void* KAPSL_ORT_CALL kapsl_ort_alloc_or_throw(void* self, std::size_t size) {
    return allocate_or_throw(self, size);
}

// For `OrtAllocator::Reserve`.
void* KAPSL_ORT_CALL kapsl_ort_reserve_or_throw(const void* self, std::size_t size) {
    return allocate_or_throw(const_cast<void*>(self), size);
}

}  // extern "C"
