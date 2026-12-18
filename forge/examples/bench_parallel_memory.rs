// Le même banc que `bench_parallel`, avec l'allocateur qui compte chaque allocation : pour
// le pic de tas de chaque phase. Ce compte (un compteur global par allocation) ralentit
// les phases parallèles : les temps de `bench_parallel` sont ceux à retenir.
//
//   cargo run --release --example bench_parallel_memory

#[global_allocator]
static ALLOC: ml::bench::allocator::TrackingAllocator = ml::bench::allocator::TrackingAllocator;

include!("bench_parallel.rs");
