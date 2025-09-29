// ================================================================
// preprocessor.rs
// ================================================================

use wgpu::*;
use std::sync::{Arc, RwLock};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Ordering;
use crate::{Result, Error, ValidationError, GpuError, CompressionError, DEFAULT_WORKGROUP_SIZE, MAX_SYMBOL_TABLE_SIZE, MAX_SYMBOL_LENGTH};
use crate::common::{
    GpuSymbolTable, GpuSymbolTableEntry, U64,
    PipelineConfig, CompressionStats
};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FsstTrainingConfig {
    pub training_iterations: u32,
    pub chunk_size: u32,
    pub workgroup_size: u32,
    pub shared_memory_size: u32,
    pub min_symbol_frequency: u32,
    pub max_symbol_length: u32,
    pub enable_hash_table: u32,
    pub enable_shared_memory: u32,
    pub enable_subgroup_optimization: u32,
    pub hash_table_size: u32,
    pub reserved: [u32; 16],
}

impl Default for FsstTrainingConfig {
    fn default() -> Self {
        Self {
            training_iterations: 5,
            chunk_size: 32 * 1024 * 1024,
            workgroup_size: DEFAULT_WORKGROUP_SIZE,
            shared_memory_size: 32768,
            min_symbol_frequency: 2,
            max_symbol_length: MAX_SYMBOL_LENGTH as u32,
            enable_hash_table: 1,
            enable_shared_memory: 1,
            enable_subgroup_optimization: 1,
            hash_table_size: 4096,
            reserved: [0u32; 16],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FrequencyCounters {
    pub symbol_counts: [u32; 512],
    pub pair_counts: [u32; 512 * 512],
    pub total_bytes: u64,
    pub reserved: [u32; 32],
}

unsafe impl Zeroable for FrequencyCounters {
    fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}
unsafe impl Pod for FrequencyCounters {}

impl Default for FrequencyCounters {
    fn default() -> Self {
        Self {
            symbol_counts: [0u32; 512],
            pair_counts: [0u32; 512 * 512],
            total_bytes: 0,
            reserved: [0u32; 32],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FsstSymbolCandidate {
    pub symbol_data: u64,
    pub symbol_length: u32,
}

#[derive(Debug, Clone, Copy)]
struct PrioritizedCandidate {
    candidate: FsstSymbolCandidate,
    gain: u64,
}

impl Ord for PrioritizedCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain.cmp(&other.gain)
            .then_with(|| self.candidate.symbol_length.cmp(&other.candidate.symbol_length))
            .then_with(|| self.candidate.symbol_data.cmp(&other.candidate.symbol_data))
    }
}

impl PartialOrd for PrioritizedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for PrioritizedCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.gain == other.gain && self.candidate == other.candidate
    }
}
impl Eq for PrioritizedCandidate {}

#[derive(Debug, Clone)]
pub struct FsstTrainingState {
    pub current_iteration: u32,
    pub best_symbol_table: Option<GpuSymbolTable>,
    pub best_gain: f64,
    pub training_history: Vec<TrainingIteration>,
}

#[derive(Debug, Clone)]
pub struct TrainingIteration {
    pub iteration: u32,
    pub symbol_count: u32,
    pub compression_gain: f64,
    pub convergence_rate: f64,
}

impl Default for FsstTrainingState {
    fn default() -> Self {
        Self {
            current_iteration: 0,
            best_symbol_table: None,
            best_gain: 0.0,
            training_history: Vec::new(),
        }
    }
}

pub struct WgsstPreprocessor {
    pub fsst_config: FsstTrainingConfig,
    pub _pipeline_config: PipelineConfig,
    pub _device: Option<Arc<Device>>,
    pub _queue: Option<Arc<Queue>>,
    pub training_state: Arc<RwLock<FsstTrainingState>>,
    pub _stats: Arc<RwLock<CompressionStats>>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PreprocessorSymbolTable {
    pub symbol_data: [u64; 255],
    pub symbol_lengths: [u32; 255],
    pub symbol_codes: [u32; 255],
    pub terminator_code: u32,
    pub active_symbol_count: u32,
    pub version: u32,
    pub average_symbol_length: f32,
    pub compression_efficiency: f32,
    pub memory_usage_efficiency: f32,
    pub reserved: [u32; 16],
}

unsafe impl Zeroable for PreprocessorSymbolTable {}
unsafe impl Pod for PreprocessorSymbolTable {}

impl Default for PreprocessorSymbolTable {
    fn default() -> Self {
        Self {
            symbol_data: [0; 255],
            symbol_lengths: [0; 255],
            symbol_codes: [0; 255],
            terminator_code: 254,
            active_symbol_count: 0,
            version: 0,
            average_symbol_length: 0.0,
            compression_efficiency: 0.0,
            memory_usage_efficiency: 0.0,
            reserved: [0u32; 16],
        }
    }
}

impl PreprocessorSymbolTable {
    pub fn serialize(&self) -> Vec<u8> {
        bytemuck::bytes_of(self).to_vec()
    }

    pub fn deserialize(bytes: &[u8]) -> Result<Self> {
        bytemuck::try_from_bytes(bytes)
            .map(|s| *s)
            .map_err(|_| Error::Validation(ValidationError::InvalidCompressedFormat {
                reason: "无法将字节反序列化为 PreprocessorSymbolTable".to_string(),
            }))
    }
}

impl WgsstPreprocessor {
    pub async fn new() -> Result<Self> {
        Self::with_config(Default::default()).await
    }

    pub async fn with_config(config: PreprocessorConfig) -> Result<Self> {
        let (device, queue) = match Self::init_webgpu().await {
            Ok((d, q)) => (Some(Arc::new(d)), Some(Arc::new(q))),
            Err(_) => (None, None),
        };

        Ok(Self {
            fsst_config: config.fsst_config,
            _pipeline_config: config.pipeline_config,
            _device: device,
            _queue: queue,
            training_state: Arc::new(RwLock::new(FsstTrainingState::default())),
            _stats: Arc::new(RwLock::new(CompressionStats::default())),
        })
    }
    
    async fn init_webgpu() -> Result<(Device, Queue)> {
        let instance = Instance::new(&InstanceDescriptor::default());
        let adapter = instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            ..Default::default()
        }).await.map_err(|_| Error::Gpu(GpuError::DeviceUnavailable))?;

        let (device, queue) = adapter.request_device(&DeviceDescriptor {
            label: Some("WGSST Preprocessor Device"),
            required_features: Features::empty(),
            required_limits: Limits::default().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }).await.map_err(|e| Error::DeviceRequest(e.to_string()))?;

        Ok((device, queue))
    }

    pub async fn train_symbol_table_fsst(&self, data: &[u8]) -> Result<GpuSymbolTable> {
        if data.is_empty() {
            return Err(Error::Validation(ValidationError::EmptyInput));
        }
        if data.len() < 1024 {
             return Err(Error::Validation(ValidationError::InputTooSmall {
                size: data.len(),
                min_size: 1024,
            }));
        }

        let mut training_state = self.training_state.write().unwrap();
        *training_state = FsstTrainingState::default();

        let mut current_table = PreprocessorSymbolTable::default();
        let sample = Self::make_sample_sync(data);

        for iteration in 0..self.fsst_config.training_iterations {
            let counters = Self::cpu_compress_and_count_sync(&sample, &current_table);
            
            let selected_candidates = Self::generate_and_select_candidates_sync(&self.fsst_config, &counters, &current_table);
            if selected_candidates.is_empty() {
                break;
            }

            let optimized_table = Self::build_preprocessor_symbol_table_sync(&selected_candidates);
            
            let gain = Self::calculate_compression_gain_table_sync(&optimized_table, &counters);
            let convergence = Self::calculate_convergence_sync(&current_table, &optimized_table);
            
            training_state.current_iteration = iteration + 1;
            training_state.training_history.push(TrainingIteration {
                iteration: iteration + 1,
                symbol_count: optimized_table.active_symbol_count,
                compression_gain: gain,
                convergence_rate: convergence,
            });

            if gain > training_state.best_gain {
                training_state.best_gain = gain;
                training_state.best_symbol_table = Some(Self::convert_to_gpu_table_sync(&optimized_table));
            }

            if convergence < 0.01 && iteration > 3 {
                break;
            }
            current_table = optimized_table;
        }

        training_state.best_symbol_table.clone().ok_or_else(|| {
            Error::Compression(CompressionError::CompressionFailed {
                reason: "Training failed to produce a valid symbol table.".to_string(),
            })
        })
    }

    fn make_sample_sync<'a>(data: &'a[u8]) -> Vec<&'a [u8]> {
        const FSST_SAMPLETARGET: usize = 1 << 14;
        const FSST_SAMPLELINE: usize = 512;

        if data.len() <= FSST_SAMPLETARGET {
            return vec![data];
        }
    
        let mut sample_data = Vec::with_capacity(FSST_SAMPLETARGET);
        let mut result_slices = Vec::new();
        let mut current_offset = 0;
    
        let total_len = data.len();
        let mut rng = 4637947_u64;
    
        while sample_data.len() < FSST_SAMPLETARGET {
            rng = rng.wrapping_mul(2971215073).wrapping_add(12345);
            let line_nr = (rng % (total_len as u64)) as usize;
            
            let line_start = line_nr;
            let line_end = (line_start + FSST_SAMPLELINE).min(total_len);
            let chunk = &data[line_start..line_end];
            
            let len_to_add = chunk.len().min(FSST_SAMPLETARGET - sample_data.len());
            sample_data.extend_from_slice(&chunk[..len_to_add]);

            result_slices.push(unsafe {
                 std::slice::from_raw_parts(sample_data.as_ptr().add(current_offset), len_to_add)
            });
            current_offset += len_to_add;
        }
        
        unsafe { std::mem::transmute(result_slices) }
    }

    fn cpu_compress_and_count_sync(data: &[&[u8]], table: &PreprocessorSymbolTable) -> Box<FrequencyCounters> {
        let counters_per_chunk: Vec<Box<FrequencyCounters>> = data.par_iter().map(|chunk| {
            let mut local_counters = Box::new(FrequencyCounters::default());
            let mut pos = 0;
            let mut prev_code = u32::MAX;

            while pos < chunk.len() {
                let (code, length) = Self::find_symbol_cpu_sync(chunk, pos, table);
                
                if (code as usize) < local_counters.symbol_counts.len() {
                    local_counters.symbol_counts[code as usize] += 1;
                }
                
                if prev_code != u32::MAX {
                    let pair_idx = prev_code as usize * 512 + code as usize;
                    if pair_idx < local_counters.pair_counts.len() {
                        local_counters.pair_counts[pair_idx] += 1;
                    }
                }
                
                prev_code = code;
                pos += length as usize;
            }
            local_counters.total_bytes += chunk.len() as u64;
            local_counters
        }).collect();

        let mut final_counters = Box::new(FrequencyCounters::default());
        for local_box in counters_per_chunk {
            for i in 0..512 {
                final_counters.symbol_counts[i] += local_box.symbol_counts[i];
            }
            for i in 0..(512 * 512) {
                final_counters.pair_counts[i] += local_box.pair_counts[i];
            }
            final_counters.total_bytes += local_box.total_bytes;
        }

        final_counters
    }

    fn find_symbol_cpu_sync(data: &[u8], pos: usize, table: &PreprocessorSymbolTable) -> (u32, u32) {
        let remaining = data.len() - pos;
        if remaining == 0 { return (255, 1); }

        let mut best_len = 0;
        let mut best_code = 0;

        for i in 0..table.active_symbol_count as usize {
            let sym_len = table.symbol_lengths[i] as usize;
            if sym_len > remaining || sym_len == 0 { continue; }
            
            let sym_data = table.symbol_data[i].to_le_bytes();
            if data[pos..pos + sym_len] == sym_data[..sym_len] {
                if sym_len > best_len {
                    best_len = sym_len;
                    best_code = table.symbol_codes[i];
                }
            }
        }
        
        if best_len > 0 {
            (best_code, best_len as u32)
        } else {
            (data[pos] as u32, 1)
        }
    }

    fn fsst_hash_sync(val: u64) -> u64 {
        const PRIME: u64 = 2971215073;
        val.wrapping_mul(PRIME) ^ (val.wrapping_mul(PRIME) >> 15)
    }
    
    fn generate_and_select_candidates_sync(fsst_config: &FsstTrainingConfig, counters: &FrequencyCounters, old_table: &PreprocessorSymbolTable) -> Vec<FsstSymbolCandidate> {
        let mut candidate_gains: HashMap<FsstSymbolCandidate, u64> = HashMap::new();

        let mut code_to_symbol = HashMap::new();
        for i in 0..256 {
            code_to_symbol.insert(i as u32, FsstSymbolCandidate { symbol_data: i as u64, symbol_length: 1 });
        }
        for i in 0..old_table.active_symbol_count as usize {
            let code = old_table.symbol_codes[i];
            code_to_symbol.insert(code, FsstSymbolCandidate {
                symbol_data: old_table.symbol_data[i],
                symbol_length: old_table.symbol_lengths[i],
            });
        }
        
        for code in 0..512 {
            if counters.symbol_counts[code] > 0 {
                if let Some(symbol) = code_to_symbol.get(&(code as u32)) {
                    let mut gain = Self::calculate_fsst_gain_sync(symbol.symbol_length, counters.symbol_counts[code]);
                    if symbol.symbol_length == 1 { gain = gain.saturating_mul(8); }
                    *candidate_gains.entry(*symbol).or_insert(0) += gain;
                }
            }
        }

        for c1 in 0..512 {
             for c2 in 0..512 {
                 let pair_idx = c1 * 512 + c2;
                 let count = counters.pair_counts[pair_idx];
                 if count >= fsst_config.min_symbol_frequency {
                    if let (Some(s1), Some(s2)) = (code_to_symbol.get(&(c1 as u32)), code_to_symbol.get(&(c2 as u32))) {
                        if s1.symbol_length + s2.symbol_length <= MAX_SYMBOL_LENGTH as u32 {
                            let new_len = s1.symbol_length + s2.symbol_length;
                            let mut new_data_bytes = [0u8; 8];
                            let s1_bytes = s1.symbol_data.to_le_bytes();
                            let s2_bytes = s2.symbol_data.to_le_bytes();
                            new_data_bytes[..s1.symbol_length as usize].copy_from_slice(&s1_bytes[..s1.symbol_length as usize]);
                            new_data_bytes[s1.symbol_length as usize..new_len as usize].copy_from_slice(&s2_bytes[..s2.symbol_length as usize]);

                            let new_symbol = FsstSymbolCandidate {
                                symbol_data: u64::from_le_bytes(new_data_bytes),
                                symbol_length: new_len,
                            };
                            let gain = Self::calculate_fsst_gain_sync(new_len, count);
                            *candidate_gains.entry(new_symbol).or_insert(0) += gain;
                        }
                    }
                }
            }
        }

        let mut candidate_heap = BinaryHeap::new();
        for (candidate, gain) in candidate_gains {
            candidate_heap.push(PrioritizedCandidate { candidate, gain });
        }

        let mut selected = Vec::new();
        let mut seen_symbols = HashSet::new();
        while let Some(prioritized) = candidate_heap.pop() {
            if selected.len() >= MAX_SYMBOL_TABLE_SIZE { break; }
            if seen_symbols.insert(prioritized.candidate.symbol_data) {
                selected.push(prioritized.candidate);
            }
        }
        selected
    }

    fn calculate_fsst_gain_sync(length: u32, frequency: u32) -> u64 {
        if frequency == 0 || length <= 1 { return 0; }
        (length as u64).saturating_sub(1).saturating_mul(frequency as u64)
    }

    fn build_preprocessor_symbol_table_sync(symbols: &[FsstSymbolCandidate]) -> PreprocessorSymbolTable {
        let mut table = PreprocessorSymbolTable::default();
        let mut sorted_symbols = symbols.to_vec();
        
        sorted_symbols.sort_by(|a, b| 
            b.symbol_length.cmp(&a.symbol_length)
            .then_with(|| a.symbol_data.cmp(&b.symbol_data))
        );

        let mut final_symbols = Vec::new();
        let mut len_groups: Vec<Vec<_>> = vec![Vec::new(); (MAX_SYMBOL_LENGTH + 1) as usize];
        for s in sorted_symbols {
            if s.symbol_length > 0 {
                len_groups[s.symbol_length as usize].push(s);
            }
        }
        
        for len in [2, 3, 4, 5, 6, 7, 8, 1].iter() {
            final_symbols.extend_from_slice(&len_groups[*len]);
        }
        
        table.active_symbol_count = std::cmp::min(final_symbols.len(), MAX_SYMBOL_TABLE_SIZE) as u32;

        for (i, symbol) in final_symbols.iter().take(table.active_symbol_count as usize).enumerate() {
            table.symbol_data[i] = symbol.symbol_data;
            table.symbol_lengths[i] = symbol.symbol_length;
            table.symbol_codes[i] = i as u32;
        }

        table
    }

    fn convert_to_gpu_table_sync(preprocessor_table: &PreprocessorSymbolTable) -> GpuSymbolTable {
        let mut gpu_table = Box::new(GpuSymbolTable::default());
        gpu_table.active_symbol_count = preprocessor_table.active_symbol_count;

        let mut one_byte_codes = [0u32; 256];
        for i in 0..256 {
            one_byte_codes[i] = (1 << 16) | (i as u32);
        }

        for i in 0..preprocessor_table.active_symbol_count as usize {
            if preprocessor_table.symbol_lengths[i] == 1 {
                let byte_val = (preprocessor_table.symbol_data[i] & 0xFF) as usize;
                let code = preprocessor_table.symbol_codes[i];
                let len = preprocessor_table.symbol_lengths[i];
                one_byte_codes[byte_val] = (len << 16) | code;
            }
        }

        for i in 0..65536 {
            gpu_table.short_codes[i] = one_byte_codes[i & 0xFF];
        }

        for i in 0..preprocessor_table.active_symbol_count as usize {
            let symbol_data = U64::from(preprocessor_table.symbol_data[i]);
            let len = preprocessor_table.symbol_lengths[i];
            let code = preprocessor_table.symbol_codes[i];
            
            let mask = if len < 8 {
                U64::from((1u64 << (len * 8)) - 1)
            } else {
                U64::from(u64::MAX)
            };
            
            let entry = GpuSymbolTableEntry {
                symbol_data,
                mask,
                code_and_len: (len << 16) | code,
                _padding: 0,
            };

            if len >= 3 {
                let hash_key = symbol_data.to_u64() & 0xFFFFFF;
                let hash_idx = (Self::fsst_hash_sync(hash_key) % gpu_table.hash_table.len() as u64) as usize;
                if gpu_table.hash_table[hash_idx].code_and_len == 0 {
                    gpu_table.hash_table[hash_idx] = entry;
                }
            } else if len == 2 {
                let short_idx = (symbol_data.to_u64() & 0xFFFF) as usize;
                gpu_table.short_codes[short_idx] = entry.code_and_len;
            }
        }
        *gpu_table
    }

    fn calculate_convergence_sync(old_table: &PreprocessorSymbolTable, new_table: &PreprocessorSymbolTable) -> f64 {
        if old_table.active_symbol_count == 0 { return 1.0; }
        
        let old_symbols: HashSet<u64> = old_table.symbol_data[..old_table.active_symbol_count as usize].iter().cloned().collect();
        let new_symbols: HashSet<u64> = new_table.symbol_data[..new_table.active_symbol_count as usize].iter().cloned().collect();
        
        let intersection_size = old_symbols.intersection(&new_symbols).count();
        let union_size = old_symbols.union(&new_symbols).count();

        if union_size == 0 { return 0.0; }
        1.0 - (intersection_size as f64 / union_size as f64)
    }

    fn calculate_compression_gain_table_sync(table: &PreprocessorSymbolTable, counters: &FrequencyCounters) -> f64 {
        let mut total_gain = 0.0;
        for i in 0..table.active_symbol_count as usize {
            let length = table.symbol_lengths[i];
            let code = table.symbol_codes[i];
            if (code as usize) < counters.symbol_counts.len() {
                let frequency = counters.symbol_counts[code as usize];
                total_gain += Self::calculate_fsst_gain_sync(length, frequency) as f64;
            }
        }
        total_gain
    }

    pub async fn preprocess_fsst(&self, data: &[u8]) -> Result<GpuSymbolTable> {
        self.train_symbol_table_fsst(data).await
    }
}

pub async fn create_fsst_preprocessor() -> Result<WgsstPreprocessor> {
    WgsstPreprocessor::new().await
}

#[derive(Debug, Clone, Default)]
pub struct PreprocessorConfig {
    pub fsst_config: FsstTrainingConfig,
    pub pipeline_config: PipelineConfig,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_fsst_preprocessor_creation() {
        let preprocessor = WgsstPreprocessor::new().await;
        assert!(preprocessor.is_ok());
    }

    #[tokio::test]
    async fn test_fsst_full_training_pipeline() {
        let test_data = b"The quick brown fox jumps over the lazy dog. ".repeat(1024);
        let preprocessor = WgsstPreprocessor::new().await.unwrap();
        let symbol_table_result = preprocessor.train_symbol_table_fsst(&test_data).await;

        if preprocessor._device.is_some() {
            assert!(symbol_table_result.is_ok());
            let table = symbol_table_result.unwrap();
            assert!(table.active_symbol_count > 0);
            assert!(table.active_symbol_count <= MAX_SYMBOL_TABLE_SIZE as u32);
        } else {
            println!("Skipping test: No suitable GPU adapter found.");
        }
    }
}