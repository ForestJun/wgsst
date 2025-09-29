// ================================================================
// benches/micro.rs
// ================================================================

#![allow(missing_docs)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
// 引入新的 API 和辅助类型
use wgsst::{
    common::{GpuSymbolTable, GpuSymbolTableEntry, U64},
};
use tokio::runtime::Runtime;

fn one_megabyte(seed: &[u8]) -> Vec<u8> {
    seed.iter().copied().cycle().take(1024 * 1024).collect()
}

// 辅助函数：手动构建一个包含特定符号的 Engine 和 GpuSymbolTable
async fn build_manual_compressor(symbols: &[(&[u8], usize)]) -> (wgsst::wgpu::WgsstWgpuEngine, GpuSymbolTable) {
    // 创建一个简单的符号表，绕过训练过程
    let mut gpu_table = GpuSymbolTable::default();

    // 直接为每个符号创建GPU符号表条目
    for (i, (symbol_bytes, len)) in symbols.iter().enumerate() {
        if i >= 255 { break; } // 限制符号数量

        let mut symbol_data = [0u8; 8];
        symbol_data[..*len].copy_from_slice(symbol_bytes);
        let symbol_u64 = u64::from_le_bytes(symbol_data);

        // 创建hash表条目
        let hash_idx = (symbol_u64 % 4096) as usize;
        gpu_table.hash_table[hash_idx] = GpuSymbolTableEntry {
            symbol_data: symbol_u64.into(),
            mask: U64::MAX, // 全匹配
            code_and_len: (i as u32) | (*len as u32) << 16,
            _padding: 0,
        };

        // 创建short code条目
        if *len == 1 {
            let code = symbol_bytes[0] as usize;
            if code < 65536 {
                gpu_table.short_codes[code] = (i as u32) | (1u32 << 16);
            }
        } else if *len == 2 {
            let code = ((symbol_bytes[0] as u16) << 8) | symbol_bytes[1] as u16;
            let code = code as usize;
            if code < 65536 {
                gpu_table.short_codes[code] = (i as u32) | (2u32 << 16);
            }
        }
    }

    gpu_table.active_symbol_count = symbols.len() as u32;
    gpu_table.version = 0x47535354; // "GSST"

    let engine = wgsst::wgpu::WgsstWgpuEngine::new(Default::default()).await.unwrap();
    (engine, gpu_table)
}


fn bench_compress(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();

    // 微基准测试不再直接测试 compress_word，因为它是一个内部实现细节。
    // 我们将测试整个压缩/解压流程，但使用手动构建的、高度可预测的符号表。

    let mut group = c.benchmark_group("cf=1");
    let test_string = one_megabyte(b"aaaaaaaa");
    group.throughput(Throughput::Bytes(test_string.len() as u64));
    group.bench_function("compress", |b| {
        let (engine, symbol_table) = rt.block_on(async {
            build_manual_compressor(&[(&[b'a'], 1)]).await
        });
        b.iter(|| {
            rt.block_on(async {
                engine.compress_parallel(&test_string, &symbol_table).await.unwrap();
            })
        })
    });
    group.finish();

    let mut group = c.benchmark_group("cf=2");
    let test_string = one_megabyte(b"ab");
    group.throughput(Throughput::Bytes(test_string.len() as u64));
    group.bench_function("compress", |b| {
        let (engine, symbol_table) = rt.block_on(async {
            build_manual_compressor(&[(&[b'a', b'b'], 2)]).await
        });
        b.iter(|| {
            rt.block_on(async {
                engine.compress_parallel(&test_string, &symbol_table).await.unwrap();
            })
        })
    });
    group.finish();

    let mut group = c.benchmark_group("cf=4");
    let test_string = one_megabyte(b"abcd");
    group.throughput(Throughput::Bytes(test_string.len() as u64));
    group.bench_function("compress", |b| {
        let (engine, symbol_table) = rt.block_on(async {
            build_manual_compressor(&[(&[b'a', b'b', b'c', b'd'], 4)]).await
        });
        b.iter(|| {
            rt.block_on(async {
                engine.compress_parallel(&test_string, &symbol_table).await.unwrap();
            })
        })
    });
    group.finish();

    let mut group = c.benchmark_group("cf=8");
    let test_string = one_megabyte(b"abcdefgh");
    group.throughput(Throughput::Bytes(test_string.len() as u64));
    
    let (engine, symbol_table) = rt.block_on(async {
        build_manual_compressor(&[(&[b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h'], 8)]).await
    });

    group.bench_function("compress", |b| {
        b.iter(|| {
            rt.block_on(async {
                engine.compress_parallel(&test_string, &symbol_table).await.unwrap();
            })
        })
    });

    let compressed = rt.block_on(async {
        engine.compress_parallel(&test_string, &symbol_table).await.unwrap()
    });

    group.bench_function("decompress", |b| {
        b.iter_with_large_drop(|| {
            rt.block_on(async {
                engine.decompress_parallel(&compressed, &symbol_table).await.unwrap()
            })
        })
    });
    group.finish();
}

criterion_group!(bench_micro, bench_compress);
criterion_main!(bench_micro);