//! Scalar forward shortest paths for grids and directed graphs.

/// Return flat indices and costs in settlement order, breaking ties by logical cell key.
// Dense scalar Dijkstra. Scan every unsettled vertex and test adjacency by
// coordinate differences, independently of runtime heap and neighbor tables.
pub fn reachable(
    terrain: &[u8; 72],
    links: &[(usize, usize, u16)],
    start: usize,
    budget: u32,
) -> Vec<(usize, u32)> {
    let key = |i: usize| (i % 6 / 3, i / 6 % 6 / 3, i / 36, i % 3, i / 6 % 3);
    let mut dist = [u64::MAX; 72];
    let mut done = [false; 72];
    let mut result = vec![];
    dist[start] = 0;
    while let Some(u) = (0..72)
        .filter(|&i| !done[i] && dist[i] <= u64::from(budget))
        .min_by_key(|&i| (dist[i], key(i)))
    {
        done[u] = true;
        result.push((u, dist[u] as u32));
        for v in 0..72 {
            if done[v] || terrain[v] == 0 {
                continue;
            }
            for &(from, to, price) in links {
                if (from, to) == (u, v) {
                    dist[v] = dist[v].min(dist[u] + u64::from(price));
                }
            }
            if u / 36 != v / 36 {
                continue;
            }
            let dx = (u % 6).abs_diff(v % 6);
            let dy = (u / 6).abs_diff(v / 6);
            let scale = match (dx, dy) {
                (0, 1) | (1, 0) => 10,
                (1, 1) if terrain[u / 6 * 6 + v % 6] != 0 && terrain[v / 6 * 6 + u % 6] != 0 => 14,
                _ => continue,
            };
            dist[v] = dist[v].min(dist[u] + scale * u64::from(terrain[v]));
        }
    }
    result
}

/// Dense Dijkstra on an explicit list of traversable, priced directed edges.
/// Scan all vertices to settle each minimum independently of CSR and heap order.
pub fn graph_reachable(
    keys: &[u64],
    edges: &[(usize, usize, u32)],
    start: usize,
    budget: u32,
) -> Vec<(usize, u32)> {
    let mut distances = vec![u64::MAX; keys.len()];
    let mut settled = vec![false; keys.len()];
    let mut result = Vec::new();
    distances[start] = 0;
    while let Some(from) = (0..keys.len())
        .filter(|&i| !settled[i] && distances[i] <= u64::from(budget))
        .min_by_key(|&i| (distances[i], keys[i]))
    {
        settled[from] = true;
        result.push((from, distances[from] as u32));
        for &(source, to, cost) in edges {
            if source == from && !settled[to] {
                distances[to] = distances[to].min(distances[from] + u64::from(cost));
            }
        }
    }
    result
}
