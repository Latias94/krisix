//! Indexed min-heap shared by sliced flow and immediate forward searches.

/// Position of a node outside the heap.
pub(crate) const NONE: u32 = u32::MAX;

/// Borrow search state briefly so callers can update distances between operations.
pub(crate) struct Frontier<'a, F> {
    pub(crate) heap: &'a mut [u32],
    pub(crate) positions: &'a mut [u32],
    pub(crate) len: &'a mut usize,
    pub(crate) key: F,
}

impl<K: Ord, F: Fn(u32) -> K> Frontier<'_, F> {
    fn heap_key(&self, pos: usize) -> K {
        (self.key)(self.heap[pos])
    }

    fn swap_heap(&mut self, a: usize, b: usize) {
        self.heap.swap(a, b);
        self.positions[self.heap[a] as usize] = a as u32;
        self.positions[self.heap[b] as usize] = b as u32;
    }

    // Only insertions and decreases can change a frontier key.
    pub(crate) fn upsert(&mut self, i: u32) {
        let pos = self.positions[i as usize];
        let mut k = if pos == NONE {
            let k = *self.len;
            *self.len += 1;
            self.heap[k] = i;
            self.positions[i as usize] = k as u32;
            k
        } else {
            pos as usize
        };
        while k != 0 {
            let parent = (k - 1) / 2;
            if self.heap_key(parent) <= self.heap_key(k) {
                break;
            }
            self.swap_heap(k, parent);
            k = parent;
        }
    }

    pub(crate) fn pop(&mut self) -> u32 {
        let i = self.heap[0];
        *self.len -= 1;
        self.swap_heap(0, *self.len);
        self.positions[i as usize] = NONE;
        let mut k = 0;
        while k < *self.len / 2 {
            let mut child = k * 2 + 1;
            if child + 1 < *self.len && self.heap_key(child + 1) < self.heap_key(child) {
                child += 1;
            }
            if self.heap_key(k) <= self.heap_key(child) {
                break;
            }
            self.swap_heap(k, child);
            k = child;
        }
        i
    }
}
