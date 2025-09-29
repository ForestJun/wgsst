// ================================================================
// common.rs
// ================================================================

use bytemuck::{Pod, Zeroable};
use std::ops::{BitAnd, BitOr, BitXor, Not, Shl, Shr, Add, Sub, Mul};
use std::time::Instant;
use crate::{Error, Result, ValidationError, DEFAULT_WORKGROUP_SIZE};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U64 {
    pub low: u32,
    pub high: u32,
}

impl U64 {
    pub const ZERO: Self = Self { low: 0, high: 0 };
    pub const ONE: Self = Self { low: 1, high: 0 };
    pub const MAX: Self = Self { low: u32::MAX, high: u32::MAX };

    pub fn to_u64(self) -> u64 {
        ((self.high as u64) << 32) | (self.low as u64)
    }

    pub fn zero() -> Self {
        Self::ZERO
    }

    pub fn from_value(value: u64) -> Self {
        Self {
            low: (value & 0xFFFFFFFF) as u32,
            high: (value >> 32) as u32,
        }
    }

    pub fn bitand(self, other: Self) -> Self {
        self & other
    }

    pub fn bitor(self, other: Self) -> Self {
        self | other
    }

    pub fn bitxor(self, other: Self) -> Self {
        self ^ other
    }

    pub fn bitnot(self) -> Self {
        !self
    }

    pub fn shr(self, shift: u32) -> Self {
        self >> shift
    }

    pub fn shl(self, shift: u32) -> Self {
        self << shift
    }

    pub fn equals(self, other: Self) -> bool {
        self == other
    }

    pub fn greater_than(self, other: Self) -> bool {
        self > other
    }

    pub fn greater_equal(self, other: Self) -> bool {
        self >= other
    }
}

impl From<u64> for U64 {
    fn from(value: u64) -> Self {
        Self {
            low: (value & 0xFFFFFFFF) as u32,
            high: (value >> 32) as u32,
        }
    }
}

impl From<U64> for u64 {
    fn from(value: U64) -> Self {
        value.to_u64()
    }
}

impl BitAnd for U64 {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        Self { low: self.low & rhs.low, high: self.high & rhs.high }
    }
}

impl BitOr for U64 {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self { low: self.low | rhs.low, high: self.high | rhs.high }
    }
}

impl BitXor for U64 {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> Self::Output {
        Self { low: self.low ^ rhs.low, high: self.high ^ rhs.high }
    }
}

impl Not for U64 {
    type Output = Self;
    fn not(self) -> Self::Output {
        Self { low: !self.low, high: !self.high }
    }
}

impl Shl<u32> for U64 {
    type Output = Self;
    fn shl(self, rhs: u32) -> Self::Output {
        let shift = rhs & 63;
        if shift == 0 { return self; }
        if shift >= 32 {
            Self { low: 0, high: self.low << (shift - 32) }
        } else {
            Self {
                low: self.low << shift,
                high: (self.high << shift) | (self.low >> (32 - shift)),
            }
        }
    }
}

impl Shr<u32> for U64 {
    type Output = Self;
    fn shr(self, rhs: u32) -> Self::Output {
        let shift = rhs & 63;
        if shift == 0 { return self; }
        if shift >= 32 {
            Self { low: self.high >> (shift - 32), high: 0 }
        } else {
            Self {
                low: (self.low >> shift) | (self.high << (32 - shift)),
                high: self.high >> shift,
            }
        }
    }
}

impl Add for U64 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        let (low, carry) = self.low.overflowing_add(rhs.low);
        let high = self.high.wrapping_add(rhs.high).wrapping_add(carry as u32);
        Self { low, high }
    }
}

impl Sub for U64 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        let (low, borrow) = self.low.overflowing_sub(rhs.low);
        let high = self.high.wrapping_sub(rhs.high).wrapping_sub(borrow as u32);
        Self { low, high }
    }
}

impl Mul for U64 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self::Output {
        let result = self.to_u64().wrapping_mul(rhs.to_u64());
        result.into()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuSymbolTableEntry {
    pub symbol_data: U64,
    pub mask: U64,
    pub code_and_len: u32,
    pub _padding: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuSymbolTable {
    pub hash_table: [GpuSymbolTableEntry; 4096],
    pub short_codes: [u32; 65536],
    pub active_symbol_count: u32,
    pub version: u32,
    pub reserved: [u32; 14],
}

unsafe impl bytemuck::Zeroable for GpuSymbolTable {}
unsafe impl bytemuck::Pod for GpuSymbolTable {}

impl Default for GpuSymbolTable {
    fn default() -> Self {
        Self {
            hash_table: [GpuSymbolTableEntry::default(); 4096],
            short_codes: [0u32; 65536],
            active_symbol_count: 0,
            version: 0x47535354,
            reserved: [0u32; 14],
        }
    }
}

impl GpuSymbolTable {
    pub fn serialize(&self) -> Vec<u8> {
        bytemuck::bytes_of(self).to_vec()
    }

    pub fn deserialize(bytes: &[u8]) -> Result<Self> {
        bytemuck::try_from_bytes(bytes)
            .map(|s| *s)
            .map_err(|_| Error::Validation(ValidationError::InvalidCompressedFormat {
                reason: "无法将字节反序列化为 GpuSymbolTable".to_string(),
            }))
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PipelineConfig {
    pub enable_async_pipeline: u32,
    pub enable_multi_queue: u32,
    pub enable_double_buffer: u32,
    pub enable_triple_buffer: u32,
    pub chunk_size: u32,
    pub buffer_count: u32,
    pub max_transfer_size: u32,
    pub transfer_alignment: u32,
    pub enable_prefetch: u32,
    pub prefetch_distance: u32,
    pub enable_vector_transfers: u32,
    pub vector_size: u32,
    pub workgroup_size: u32,
    pub max_workgroups: u32,
    pub reserved: [u32; 16],
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            enable_async_pipeline: 1,
            enable_multi_queue: 1,
            enable_double_buffer: 1,
            enable_triple_buffer: 0,
            chunk_size: 32 * 1024 * 1024,
            buffer_count: 2,
            max_transfer_size: 64 * 1024 * 1024,
            transfer_alignment: 128,
            enable_prefetch: 1,
            prefetch_distance: 4,
            enable_vector_transfers: 1,
            vector_size: 16,
            workgroup_size: DEFAULT_WORKGROUP_SIZE,
            max_workgroups: 65535,
            reserved: [0u32; 16],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ChunkConfig {
    pub chunk_index: u32,
    pub chunk_size: u32,
    pub data_offset: u32,
    pub total_chunks: u32,
    pub chunk_status: u32,
    pub priority: u32,
    pub reserved: [u32; 8],
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            chunk_index: 0,
            chunk_size: 0,
            data_offset: 0,
            total_chunks: 0,
            chunk_status: 0,
            priority: 0,
            reserved: [0u32; 8],
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StatsTracker {
    pub stats: CompressionStats,
    start_time: Option<Instant>,
}

impl StatsTracker {
    pub fn new() -> Self {
        Default::default()
    }

    pub fn start(&mut self) {
        self.start_time = Some(Instant::now());
    }

    pub fn end_compression(&mut self, original_size: u64, compressed_size: u64) {
        if let Some(start) = self.start_time.take() {
            self.stats.compression_time_ns = start.elapsed().as_nanos() as u64;
            self.stats.compressed_bytes = compressed_size;
            self.stats.decompressed_bytes = original_size;
        }
    }

    pub fn end_decompression(&mut self, compressed_size: u64, decompressed_size: u64) {
        if let Some(start) = self.start_time.take() {
            self.stats.decompression_time_ns = start.elapsed().as_nanos() as u64;
            self.stats.compressed_bytes = compressed_size;
            self.stats.decompressed_bytes = decompressed_size;
        }
    }

    pub fn reset(&mut self) {
        self.stats = CompressionStats::default();
        self.start_time = None;
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct CompressionStats {
    pub compressed_bytes: u64,
    pub decompressed_bytes: u64,
    pub compression_time_ns: u64,
    pub decompression_time_ns: u64,
    pub gpu_compute_time_ns: u64,
    pub transfer_time_ns: u64,
    pub training_time_ns: u64,
    pub training_iterations: u32,
    pub avg_compression_ratio: f32,
    pub peak_compression_throughput: f32,
    pub peak_decompression_throughput: f32,
    pub gpu_utilization: f32,
    pub memory_bandwidth_utilization: f32,
    pub cache_hit_rate: f32,
    pub atomic_contention_rate: f32,
    pub error_count: u32,
    pub retry_count: u32,
    pub reserved: [u32; 16],
}

impl CompressionStats {
    pub fn compression_throughput(&self) -> f64 {
        if self.compression_time_ns == 0 {
            0.0
        } else {
            (self.compressed_bytes as f64 / (1024.0 * 1024.0)) /
            (self.compression_time_ns as f64 / 1e9)
        }
    }

    pub fn decompression_throughput(&self) -> f64 {
        if self.decompression_time_ns == 0 {
            0.0
        } else {
            (self.decompressed_bytes as f64 / (1024.0 * 1024.0)) /
            (self.decompression_time_ns as f64 / 1e9)
        }
    }

    pub fn compression_ratio(&self) -> f64 {
        if self.compressed_bytes == 0 {
            0.0
        } else {
            self.decompressed_bytes as f64 / self.compressed_bytes as f64
        }
    }

    pub fn update_peak_throughput(&mut self) {
        let current_comp = self.compression_throughput() as f32;
        let current_decomp = self.decompression_throughput() as f32;

        if current_comp > self.peak_compression_throughput {
            self.peak_compression_throughput = current_comp;
        }
        if current_decomp > self.peak_decompression_throughput {
            self.peak_decompression_throughput = current_decomp;
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

pub fn align_size(size: usize, alignment: usize) -> usize {
    (size + alignment - 1) & !(alignment - 1)
}

pub fn validate_buffer_size(size: u64, min_size: u64, max_size: u64) -> Result<()> {
    if size < min_size {
        return Err(Error::Validation(ValidationError::InputTooSmall {
            size: size as usize,
            min_size: min_size as usize,
        }));
    }
    if size > max_size {
        return Err(Error::Validation(ValidationError::InputTooLarge {
            size: size as usize,
            max_size: max_size as usize,
        }));
    }
    Ok(())
}

pub fn calculate_workgroup_count(element_count: u32, workgroup_size: u32) -> u32 {
    (element_count + workgroup_size - 1) / workgroup_size
}

pub fn calculate_chunk_count(total_size: u64, chunk_size: u64) -> u32 {
    ((total_size + chunk_size - 1) / chunk_size) as u32
}

pub fn safe_byte_slice(data: &[u8], start: usize, length: usize) -> Result<&[u8]> {
    if start + length > data.len() {
        return Err(Error::Validation(ValidationError::InvalidCompressedFormat {
            reason: format!("字节切片越界：start={}, length={}, 总大小={}",
                           start, length, data.len()),
        }));
    }
    Ok(&data[start..start + length])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_u64_conversions() {
        let test_values = [0u64, 1u64, 0x123456789ABCDEF0u64, u64::MAX];

        for &value in &test_values {
            let u64_obj = U64::from(value);
            let converted_back = u64_obj.to_u64();
            assert_eq!(value, converted_back, "U64转换应该保持一致性");
        }
    }

    #[test]
    fn test_u64_bitwise_operations() {
        let a_val = 0x123456789ABCDEF0u64;
        let b_val = 0xFEDCBA9876543210u64;
        let a = U64::from(a_val);
        let b = U64::from(b_val);

        assert_eq!(a.bitand(b).to_u64(), a_val & b_val);
        assert_eq!(a.bitor(b).to_u64(), a_val | b_val);
        assert_eq!(a.bitxor(b).to_u64(), a_val ^ b_val);
    }

    #[test]
    fn test_u64_shift_operations() {
        let value = U64::from(0x123456789ABCDEF0u64);

        let shr_result = value.shr(4);
        let expected_shr = 0x0123456789ABCDEFu64;
        assert_eq!(shr_result.to_u64(), expected_shr);

        let shl_result = value.shl(4);
        let expected_shl = 0x23456789ABCDEF00u64;
        assert_eq!(shl_result.to_u64(), expected_shl);
    }

    #[test]
    fn test_u64_comparisons() {
        let a = U64::from(0x123456789ABCDEF0u64);
        let b = U64::from(0x123456789ABCDEF0u64);
        let c = U64::from(0x123456789ABCDEF1u64);

        assert!(a.equals(b));
        assert!(!a.equals(c));
        assert!(c.greater_than(a));
        assert!(c.greater_equal(a));
        assert!(a.greater_equal(b));
    }

    #[test]
    fn test_gpu_symbol_table() {
        let table = GpuSymbolTable::default();

        assert_eq!(table.version, 0x47535354);
        assert_eq!(table.active_symbol_count, 0);
        assert_eq!(table.hash_table.len(), 4096);
        assert_eq!(table.short_codes.len(), 65536);
    }

    #[test]
    fn test_pipeline_config() {
        let config = PipelineConfig::default();

        assert_eq!(config.enable_async_pipeline, 1);
        assert_eq!(config.enable_multi_queue, 1);
        assert_eq!(config.workgroup_size, DEFAULT_WORKGROUP_SIZE);
        assert_eq!(config.chunk_size, 32 * 1024 * 1024);
    }

    #[test]
    fn test_compression_stats() {
        let mut stats = CompressionStats::default();

        assert_eq!(stats.compressed_bytes, 0);
        assert_eq!(stats.decompressed_bytes, 0);
        assert_eq!(stats.compression_time_ns, 0);
        assert_eq!(stats.decompression_time_ns, 0);

        stats.compressed_bytes = 1024;
        stats.decompressed_bytes = 2048;
        stats.compression_time_ns = 1_000_000_000;

        let throughput = stats.compression_throughput();
        assert!((throughput - 0.0009765625).abs() < 0.0001);

        let ratio = stats.compression_ratio();
        assert!((ratio - 2.0).abs() < 0.0001);
    }

    #[test]
    fn test_utility_functions() {
        assert_eq!(align_size(100, 64), 128);
        assert_eq!(align_size(64, 64), 64);
        assert_eq!(align_size(63, 64), 64);

        assert!(validate_buffer_size(1024, 512, 2048).is_ok());
        assert!(validate_buffer_size(256, 512, 2048).is_err());
        assert!(validate_buffer_size(4096, 512, 2048).is_err());

        assert_eq!(calculate_workgroup_count(1000, 256), 4);
        assert_eq!(calculate_workgroup_count(256, 256), 1);
        assert_eq!(calculate_workgroup_count(255, 256), 1);

        assert_eq!(calculate_chunk_count(1000, 256), 4);
        assert_eq!(calculate_chunk_count(256, 256), 1);

        let data = b"hello world";
        assert!(safe_byte_slice(data, 0, 11).is_ok());
        assert!(safe_byte_slice(data, 6, 5).is_ok());
        assert!(safe_byte_slice(data, 6, 6).is_err());
        assert!(safe_byte_slice(data, 0, 12).is_err());
    }
}