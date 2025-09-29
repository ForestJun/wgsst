// ================================================================
// lib.rs
// ================================================================

pub mod wgpu;
pub mod preprocessor;
pub mod common;

use thiserror::Error;
use crate::common::CompressionStats;
pub use wgpu::{Compressor, ThreadSafeCompressor, CompressorConfig};
pub use preprocessor::{WgsstPreprocessor, PreprocessorConfig, PreprocessorSymbolTable};

#[derive(Error, Debug)]
pub enum ValidationError {
    #[error("输入数据不能为空")]
    EmptyInput,
    #[error("输入数据过大: {size} bytes, 最大允许: {max_size} bytes")]
    InputTooLarge { size: usize, max_size: usize },
    #[error("输入数据过小: {size} bytes, 最小需要: {min_size} bytes")]
    InputTooSmall { size: usize, min_size: usize },
    #[error("无效的压缩数据格式: {reason}")]
    InvalidCompressedFormat { reason: String },
    #[error("数据完整性验证失败")]
    IntegrityCheckFailed,
    #[error("符号表损坏: {reason}")]
    SymbolTableCorrupted { reason: String },
}

#[derive(Error, Debug)]
pub enum GpuError {
    #[error("GPU 设备不可用")]
    DeviceUnavailable,
    #[error("GPU 设备丢失")]
    DeviceLost,
    #[error("GPU 内存不足: 需要 {needed} bytes, 可用 {available} bytes")]
    InsufficientMemory { needed: u64, available: u64 },
    #[error("GPU 缓冲区创建失败: {reason}")]
    BufferCreationFailed { reason: String },
    #[error("GPU 计算管线创建失败: {reason}")]
    PipelineCreationFailed { reason: String },
    #[error("GPU 着色器编译失败: {stage}: {error}")]
    ShaderCompilationFailed { stage: String, error: String },
    #[error("GPU 操作超时: {operation} 超过 {timeout_ms}ms")]
    OperationTimeout { operation: String, timeout_ms: u64 },
    #[error("缓冲区异步操作失败: {0}")]
    BufferAsync(String),
}

#[derive(Error, Debug)]
pub enum MemoryError {
    #[error("内存分配失败: 请求 {requested} bytes")]
    AllocationFailed { requested: usize },
    #[error("内存不足: 需要 {needed} bytes, 可用 {available} bytes")]
    InsufficientMemory { needed: usize, available: usize },
    #[error("缓冲区大小不匹配: 预期 {expected}, 实际 {actual}")]
    BufferSizeMismatch { expected: usize, actual: usize },
}

#[derive(Error, Debug)]
pub enum SymbolTableError {
    #[error("符号表已满: 当前 {current} 个符号, 最大 {max_symbols} 个")]
    SymbolTableFull { current: usize, max_symbols: usize },
    #[error("符号频率过低: 符号出现 {count} 次, 最小要求 {min_count} 次")]
    SymbolFrequencyTooLow { count: usize, min_count: usize },
    #[error("符号冲突")]
    SymbolConflict,
    #[error("解码表构建失败: {reason}")]
    DecodeTableBuildFailed { reason: String },
}

#[derive(Error, Debug)]
pub enum CompressionError {
    #[error("压缩失败: {reason}")]
    CompressionFailed { reason: String },
    #[error("解压缩失败: {reason}")]
    DecompressionFailed { reason: String },
    #[error("压缩率过低: 压缩后 {compressed} bytes > 原始 {original} bytes")]
    PoorCompressionRatio { compressed: usize, original: usize },
    #[error("训练数据不足: {current} bytes, 最小需要 {min_required} bytes")]
    InsufficientTrainingData { current: usize, min_required: usize },
}

#[derive(Error, Debug)]
pub enum ConfigError {
    #[error("无效的配置参数: {parameter} = {value}: {reason}")]
    InvalidParameter { parameter: String, value: String, reason: String },
    #[error("配置参数缺失: {parameter}")]
    MissingParameter { parameter: String },
    #[error("参数范围超出限制: {parameter} = {value}, 范围 [{min}, {max}]")]
    ParameterOutOfRange { parameter: String, value: String, min: String, max: String },
}

#[derive(Error, Debug)]
pub enum Error {
    #[error("验证错误: {0}")]
    Validation(#[from] ValidationError),
    #[error("GPU 错误: {0}")]
    Gpu(#[from] GpuError),
    #[error("内存错误: {0}")]
    Memory(#[from] MemoryError),
    #[error("符号表错误: {0}")]
    SymbolTable(#[from] SymbolTableError),
    #[error("压缩错误: {0}")]
    Compression(#[from] CompressionError),
    #[error("配置错误: {0}")]
    Config(#[from] ConfigError),
    #[error("设备请求错误: {0}")]
    DeviceRequest(String),
    #[error("通道接收错误: {0}")]
    ChannelReceive(#[from] std::sync::mpsc::RecvError),
    #[error("异步操作取消: {0}")]
    Canceled(#[from] futures_channel::oneshot::Canceled),
    #[error("WebGPU 错误: {0}")]
    WebGPU(String),
    #[error("无效输入: {0}")]
    InvalidInput(String),
    #[error("未分类错误: {0}")]
    Other(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ErrorSeverity {
    Warning,
    Minor,
    Major,
    Critical,
}

#[derive(Debug, Clone)]
pub struct RecoverySuggestion {
    pub action: String,
    pub success_rate: f64,
    pub requires_reset: bool,
}

pub trait ErrorExt {
    fn severity(&self) -> ErrorSeverity;
    fn recovery_suggestion(&self) -> Option<RecoverySuggestion>;
    fn is_retryable(&self) -> bool;
    fn error_code(&self) -> &'static str;
    fn error_category(&self) -> &'static str;
}

impl ErrorExt for Error {
    fn severity(&self) -> ErrorSeverity {
        match self {
            Error::Validation(_) => ErrorSeverity::Minor,
            Error::Gpu(GpuError::DeviceLost) => ErrorSeverity::Critical,
            Error::Gpu(GpuError::ShaderCompilationFailed { .. }) => ErrorSeverity::Critical,
            Error::Memory(_) => ErrorSeverity::Major,
            Error::SymbolTable(_) => ErrorSeverity::Major,
            Error::Compression(_) => ErrorSeverity::Major,
            Error::Config(_) => ErrorSeverity::Minor,
            _ => ErrorSeverity::Major,
        }
    }

    fn recovery_suggestion(&self) -> Option<RecoverySuggestion> {
        Some(RecoverySuggestion {
            action: "检查输入数据和系统状态后重试".to_string(),
            success_rate: 0.5,
            requires_reset: true,
        })
    }

    fn is_retryable(&self) -> bool {
        !matches!(self, Error::Validation(_) | Error::Gpu(GpuError::DeviceLost) | Error::Config(_))
    }

    fn error_code(&self) -> &'static str {
        match self {
            Error::Validation(_) => "VALIDATION_ERROR",
            Error::Gpu(_) => "GPU_ERROR",
            Error::Memory(_) => "MEMORY_ERROR",
            Error::SymbolTable(_) => "SYMBOL_TABLE_ERROR",
            Error::Compression(_) => "COMPRESSION_ERROR",
            Error::Config(_) => "CONFIG_ERROR",
            Error::DeviceRequest(_) => "DEVICE_REQUEST_ERROR",
            Error::ChannelReceive(_) => "CHANNEL_RECEIVE_ERROR",
            Error::WebGPU(_) => "WEBGPU_ERROR",
            Error::InvalidInput(_) => "INVALID_INPUT_ERROR",
            Error::Other(_) => "OTHER_ERROR",
            Error::Canceled(_) => "CANCELED_ERROR",
        }
    }

    fn error_category(&self) -> &'static str {
        match self {
            Error::Validation(_) => "数据验证",
            Error::Gpu(_) => "GPU操作",
            Error::Memory(_) => "内存管理",
            Error::SymbolTable(_) => "符号表",
            Error::Compression(_) => "压缩算法",
            Error::Config(_) => "配置管理",
            Error::DeviceRequest(_) => "设备请求",
            Error::ChannelReceive(_) => "通道通信",
            Error::WebGPU(_) => "WebGPU",
            Error::InvalidInput(_) => "输入验证",
            Error::Other(_) => "其他",
            Error::Canceled(_) => "操作取消",
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_WORKGROUP_SIZE: u32 = 256;
pub const MAX_SYMBOL_TABLE_SIZE: usize = 255;
pub const TERMINATOR_CODE: u8 = 254;
pub const DEFAULT_COMPRESSION_LEVEL: u8 = 6;
pub const MAX_SYMBOL_LENGTH: u8 = 8;

pub const TARGET_COMPRESSION_THROUGHPUT: f64 = 2000.0;
pub const TARGET_DECOMPRESSION_THROUGHPUT: f64 = 191000.0;
pub const TARGET_COMPRESSION_RATIO: f64 = 2.74;
pub const TARGET_GPU_MEMORY_UTILIZATION: f64 = 80.0;
pub const TARGET_GPU_COMPUTE_UTILIZATION: f64 = 90.0;

pub async fn create_preprocessor() -> Result<WgsstPreprocessor> {
    WgsstPreprocessor::new().await
}

pub async fn create_preprocessor_with_config(config: PreprocessorConfig) -> Result<WgsstPreprocessor> {
    WgsstPreprocessor::with_config(config).await
}

pub trait CompressionTrait {
    fn compress(&mut self, data: &[u8]) -> Result<Vec<u8>>;
    fn decompress(&mut self, compressed: &[u8]) -> Result<Vec<u8>>;
    fn get_stats(&self) -> Result<CompressionStats>;
    fn reset_stats(&mut self) -> Result<()>;
}

pub trait AsyncCompressionTrait {
    fn compress_async(&self, data: &[u8]) -> impl std::future::Future<Output = Result<Vec<u8>>> + Send;
    fn decompress_async(&self, compressed: &[u8]) -> impl std::future::Future<Output = Result<Vec<u8>>> + Send;
    fn get_stats_async(&self) -> impl std::future::Future<Output = Result<CompressionStats>> + Send;
    fn reset_stats_async(&self) -> impl std::future::Future<Output = Result<()>> + Send;
}

pub fn calculate_compression_ratio(original_size: usize, compressed_size: usize) -> f64 {
    if compressed_size == 0 {
        return 0.0;
    }
    original_size as f64 / compressed_size as f64
}

pub fn calculate_throughput(bytes_processed: usize, duration_nanos: u64) -> f64 {
    if duration_nanos == 0 {
        return 0.0;
    }
    (bytes_processed as f64 / (1024.0 * 1024.0)) / (duration_nanos as f64 / 1e9)
}

pub fn validate_compression(original: &[u8], compressed: &[u8], decompressed: &[u8]) -> bool {
    original == decompressed && !compressed.is_empty()
}

pub async fn check_gpu_compatibility() -> Result<bool> {
    match wgpu::WgsstWgpuEngine::new(Default::default()).await {
        Ok(_) => Ok(true),
        Err(Error::Gpu(_)) => Ok(false),
        Err(e) => Err(e),
    }
}

pub fn get_system_info() -> SystemInfo {
    SystemInfo {
        version: VERSION.to_string(),
        target_compression_throughput: TARGET_COMPRESSION_THROUGHPUT,
        target_decompression_throughput: TARGET_DECOMPRESSION_THROUGHPUT,
        target_compression_ratio: TARGET_COMPRESSION_RATIO,
        max_symbol_length: MAX_SYMBOL_LENGTH,
        max_symbol_table_size: MAX_SYMBOL_TABLE_SIZE,
        default_workgroup_size: DEFAULT_WORKGROUP_SIZE,
    }
}

#[derive(Debug, Clone)]
pub struct SystemInfo {
    pub version: String,
    pub target_compression_throughput: f64,
    pub target_decompression_throughput: f64,
    pub target_compression_ratio: f64,
    pub max_symbol_length: u8,
    pub max_symbol_table_size: usize,
    pub default_workgroup_size: u32,
}

pub fn check_version_compatibility(required_version: &str) -> bool {
    VERSION == required_version
}

pub fn get_supported_features() -> Vec<&'static str> {
    vec![
        "webgpu",
        "async",
        "thread-safe",
        "gpu-memory-pooling",
        "block-parallelism",
        "split-parallelism",
        "shared-memory-caching",
        "adaptive-terminator",
        "error-recovery",
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgpu::WgpuConfig;

    #[tokio::test]
    async fn test_full_workflow() {
        let test_data = b"The quick brown fox jumps over the lazy dog. ".repeat(1024);

        let preprocessor_result = create_preprocessor().await;
        if preprocessor_result.is_err() {
            println!("Skipping test: No suitable GPU adapter found.");
            return;
        }
        let preprocessor = preprocessor_result.unwrap();

        let table_result = preprocessor.train_symbol_table_fsst(&test_data).await;
        assert!(table_result.is_ok());
        let symbol_table = table_result.unwrap();

        let compressor_result = Compressor::with_symbol_table(WgpuConfig::default(), symbol_table).await;
        assert!(compressor_result.is_ok());
        let mut compressor = compressor_result.unwrap();

        let compressed_result = compressor.compress(&test_data).await;
        assert!(compressed_result.is_ok());
        let compressed = compressed_result.unwrap();

        let decompressed_result = compressor.decompress(&compressed).await;
        assert!(decompressed_result.is_ok());
        let decompressed = decompressed_result.unwrap();

        assert_eq!(test_data.to_vec(), decompressed);
        println!("✅ Full workflow test passed.");
    }
    
    #[tokio::test]
    async fn test_create_preprocessor() {
        let result = create_preprocessor().await;
        match result {
            Ok(_) => println!("✅ 成功创建预处理器"),
            Err(e) => println!("⚠️ 创建预处理器失败: {}", e),
        }
    }

    #[test]
    fn test_calculate_compression_ratio() {
        let ratio = calculate_compression_ratio(100, 50);
        assert!((ratio - 2.0).abs() < 0.001);
    }

    #[test]
    fn test_calculate_throughput() {
        let throughput = calculate_throughput(1024 * 1024, 1_000_000_000);
        assert!((throughput - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_validate_compression() {
        let original = b"hello world";
        let compressed = b"compressed";
        let decompressed = b"hello world";

        assert!(validate_compression(original, compressed, decompressed));
    }

    #[test]
    fn test_system_info() {
        let info = get_system_info();
        assert!(!info.version.is_empty());
        assert_eq!(info.max_symbol_length, MAX_SYMBOL_LENGTH);
        assert_eq!(info.max_symbol_table_size, MAX_SYMBOL_TABLE_SIZE);
    }
}