//! Delta debugging of ordered traces.

/// Delete chunks until no single deletion preserves the given failure.
/// The predicate must be deterministic and match the original failure class.
/// Returns the original trace if it does not reproduce.
pub fn ddmin<T: Clone>(input: &[T], mut reproduces: impl FnMut(&[T]) -> bool) -> Vec<T> {
    let mut current = input.to_vec();
    if !reproduces(&current) {
        return current;
    }
    if reproduces(&[]) {
        return Vec::new();
    }
    let mut partitions = 2;
    while current.len() > 1 {
        let size = current.len().div_ceil(partitions);
        let mut reduced = false;
        for start in (0..current.len()).step_by(size) {
            let end = (start + size).min(current.len());
            let candidate: Vec<_> = current[..start]
                .iter()
                .chain(&current[end..])
                .cloned()
                .collect();
            if reproduces(&candidate) {
                current = candidate;
                partitions = (partitions - 1).max(2);
                reduced = true;
                break;
            }
        }
        if !reduced {
            if partitions >= current.len() {
                break;
            }
            partitions = (2 * partitions).min(current.len());
        }
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_required_order() {
        let input = [1, 2, 3, 4, 5, 6, 7];
        assert_eq!(ddmin(&input, |s| s.contains(&2) && s.contains(&6)), [2, 6]);
        assert!(ddmin(&input, |_| true).is_empty());
        assert_eq!(ddmin(&input, |_| false), input);
        assert_eq!(ddmin(&input, |s| s.contains(&5)), [5]);
    }
}
