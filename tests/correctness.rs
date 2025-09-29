// ================================================================
// tests/correctness.rs
// ================================================================

//! Correctness tests for FSST.

#![cfg(test)]

use wgsst::{preprocessor::PreprocessorSymbolTable as GpuSymbolTable, Compressor};

static PREAMBLE: &str = r#"
When in the Course of human events, it becomes necessary for one people to dissolve
the political bands which have connected them with another, and to assume among the
powers of the earth, the separate and equal station to which the Laws of Nature and
of Nature's God entitle them, a decent respect to the opinions of mankind requires
that they should declare the causes which impel them to the separation."#;

static DECLARATION: &str = include_str!("./fixtures/declaration.txt");

static ART_OF_WAR: &str = include_str!("./fixtures/art_of_war.txt");

#[tokio::test]
async fn test_basic() {
    let mut compressor = Compressor::with_config(Default::default()).await.unwrap();
    let final_output = compressor.compress(PREAMBLE.as_bytes()).await.unwrap();
    let decompressed = compressor.decompress(&final_output).await.unwrap();
    assert_eq!(decompressed, PREAMBLE.as_bytes());
}

#[tokio::test]
async fn test_train_on_empty() {
    let mut compressor = Compressor::with_config(Default::default()).await.unwrap();
    let text = "the quick brown fox jumped over the lazy dog".as_bytes();
    let final_output = compressor.compress(text).await.unwrap();
    let decompressed = compressor.decompress(&final_output).await.unwrap();
    assert_eq!(decompressed, text);
}

#[tokio::test]
async fn test_one_byte() {
    let mut compressor = Compressor::with_config(Default::default()).await.unwrap();
    let data = &[1u8];
    let final_output = compressor.compress(data).await.unwrap();
    let decompressed = compressor.decompress(&final_output).await.unwrap();
    assert_eq!(decompressed, data);
}

#[tokio::test]
async fn test_zeros() {
    let mut compressor = Compressor::with_config(Default::default()).await.unwrap();
    let data_to_compress = &[4, 0];
    let final_output = compressor.compress(data_to_compress).await.unwrap();
    let decompressed = compressor.decompress(&final_output).await.unwrap();
    assert_eq!(decompressed, data_to_compress);
}

#[cfg_attr(miri, ignore)]
#[tokio::test]
async fn test_large() {
    let mut compressor = Compressor::with_config(Default::default()).await.unwrap();
    let massive: Vec<u8> = DECLARATION
        .bytes()
        .cycle()
        .take(16 * 1_024 * 1_024)
        .collect();
    let final_output = compressor.compress(&massive).await.unwrap();
    let decompressed = compressor.decompress(&final_output).await.unwrap();
    assert_eq!(decompressed, massive);
}

#[tokio::test]
async fn test_chinese() {
    let mut compressor = Compressor::with_config(Default::default()).await.unwrap();
    let final_output = compressor.compress(ART_OF_WAR.as_bytes()).await.unwrap();
    let decompressed = compressor.decompress(&final_output).await.unwrap();
    assert_eq!(decompressed, ART_OF_WAR.as_bytes());
}

#[tokio::test]
async fn test_large_with_rebuild_simulation() {
    let mut compressor = Compressor::with_config(Default::default()).await.unwrap();
    let final_output = compressor.compress(DECLARATION.as_bytes()).await.unwrap();

    let symbol_table_size = std::mem::size_of::<GpuSymbolTable>();
    assert!(final_output.len() >= symbol_table_size);
    let (table_bytes, _data_bytes) = final_output.split_at(symbol_table_size);
    
    let _rebuilt_symbol_table = GpuSymbolTable::deserialize(table_bytes).unwrap();

    let decompressed = compressor.decompress(&final_output).await.unwrap();
    assert_eq!(
        unsafe { std::str::from_utf8_unchecked(&decompressed) },
        DECLARATION,
    );
}