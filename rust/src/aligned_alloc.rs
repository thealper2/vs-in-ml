//! Control for memory alignment: the system allocator, with 64-byte alignment.
use std::alloc::{GlobalAlloc, Layout, System};

struct Aligned;

fn widen(layout: Layout) -> Layout {
    layout.align_to(64).expect("size stays valid")
}

// SAFETY: every call forwards to `System` with the same widened layout.
unsafe impl GlobalAlloc for Aligned {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        System.alloc(widen(layout))
    }
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        System.dealloc(block, widen(layout))
    }
}

#[global_allocator]
static ALLOCATOR: Aligned = Aligned;
