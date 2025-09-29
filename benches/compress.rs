// ================================================================
// benches/compress.rs
// ================================================================

//! Benchmarks for FSST compression, decompression, and symbol table training.
//!
//! We use the dbtext data at https://github.com/cwida/fsst/tree/master/paper/dbtext
//!

#![allow(missing_docs)]
use core::str;
use std::{
    error::Error,
    fs::{self, DirBuilder, File},
    io::{Read, Write},
    path::Path,
};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use curl::easy::Easy;
// 引入新的 API
use wgsst::{WgsstPreprocessor, Compressor};
use tokio::runtime::Runtime;

fn download_dataset(url: &str, path: impl AsRef<Path>) -> Result<(), Box<dyn Error>> {
    let target = path.as_ref();

    let mut dir_builder = DirBuilder::new();
    dir_builder.recursive(true);

    dir_builder.create(target.parent().unwrap())?;

    // Avoid downloading the file twice.
    if target.exists() {
        return Ok(());
    }

    let mut handle = Easy::new();

    let mut buffer = Vec::new();
    handle.url(url)?;
    {
        let mut transfer = handle.transfer();
        transfer.write_function(|data| {
            buffer.extend_from_slice(data);
            Ok(data.len())
        })?;
        transfer.perform()?;
    }

    let mut output = File::create(target)?;
    match output.write_all(&buffer) {
        Ok(()) => {}
        Err(err) => {
            // cleanup in case of failure
            fs::remove_file(target).unwrap();
            return Err(Box::new(err));
        }
    }

    Ok(())
}

#[allow(clippy::use_debug)]
fn bench_dbtext(c: &mut Criterion) {
    // 创建一个 Tokio 运行时来执行异步代码
    let rt = Runtime::new().unwrap();

    fn run_dataset_bench(name: &str, url: &str, path: &str, c: &mut Criterion, rt: &Runtime) {
        let mut group = c.benchmark_group(name);
        download_dataset(url, path).unwrap();

        let mut buf = Vec::new();
        {
            let mut file = File::open(path).unwrap();
            file.read_to_end(&mut buf).unwrap();
        }

        group.bench_function("train-and-compress", |b| {
            b.iter_with_large_drop(|| {
                rt.block_on(async {
                    let mut preprocessor = WgsstPreprocessor::new().await.unwrap();
                    let symbol_table = preprocessor.train_symbol_table_fsst(&buf).await.unwrap();
                    let mut compressor = Compressor::with_config(Default::default()).await.unwrap();
                    // 使用新的异步压缩 API
                    compressor.compress(&buf).await.unwrap()
                })
            });
        });

        let (symbol_table, mut compressor) = rt.block_on(async {
            let mut preprocessor = WgsstPreprocessor::new().await.unwrap();
            let symbol_table = preprocessor.train_symbol_table_fsst(&buf).await.unwrap();
            let compressor = Compressor::with_config(Default::default()).await.unwrap();
            (symbol_table, compressor)
        });

        group.throughput(Throughput::Bytes(buf.len() as u64));
        group.bench_function("compress-only", |b| {
            b.iter(|| {
                rt.block_on(async {
                    // 使用新的异步压缩 API
                    compressor.compress(&buf).await.unwrap();
                })
            });
        });

        let compressed = rt.block_on(async {
            compressor.compress(&buf).await.unwrap()
        });

        group.bench_function("decompress", |b| {
            b.iter_with_large_drop(|| {
                rt.block_on(async {
                    // 使用新的异步解压 API
                    compressor.decompress(&compressed).await.unwrap()
                })
            });
        });

        group.finish();

        // Report the compression factor for this dataset.
        let uncompressed_size = buf.len();
        let compressed_size = compressed.len();
        let cf = (uncompressed_size as f64) / (compressed_size as f64);
        println!(
            "compressed {name} {uncompressed_size} => {compressed_size}B (compression factor {cf:.2}:1)"
        );
    }

    run_dataset_bench(
        "dbtext/wikipedia",
        "https://raw.githubusercontent.com/cwida/fsst/4e188a/paper/dbtext/wikipedia",
        "benches/data/wikipedia",
        c,
        &rt,
    );

    run_dataset_bench(
        "dbtext/l_comment",
        "https://raw.githubusercontent.com/cwida/fsst/4e188a/paper/dbtext/l_comment",
        "benches/data/l_comment",
        c,
        &rt,
    );

    run_dataset_bench(
        "dbtext/urls",
        "https://raw.githubusercontent.com/cwida/fsst/4e188a/paper/dbtext/urls",
        "benches/data/urls",
        c,
        &rt,
    );
}

criterion_group!(compress_bench, bench_dbtext);
criterion_main!(compress_bench);