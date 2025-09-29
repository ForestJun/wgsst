// ================================================================
// wgpu.rs
// ================================================================

use wgpu::*;
use std::sync::{Arc, Mutex};
use crate::{Error, Result, GpuError, ValidationError};
use crate::preprocessor::{WgsstPreprocessor, PreprocessorConfig};
use crate::common::{CompressionStats, GpuSymbolTable};
use bytemuck::{Pod, Zeroable};
use futures_channel::oneshot;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GsstBlockHeader {
    pub original_size: u32,
    pub compressed_size: u32,
    pub block_index: u32,
    pub checksum: u32,
}

#[derive(Debug, Clone)]
pub struct CompressorConfig {
    pub wgpu_config: WgpuConfig,
    pub preprocessor_config: PreprocessorConfig,
    pub enable_preprocessing: bool,
}

impl Default for CompressorConfig {
    fn default() -> Self {
        Self {
            wgpu_config: WgpuConfig::default(),
            preprocessor_config: PreprocessorConfig::default(),
            enable_preprocessing: true,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WgpuConfig {
    pub compression_chunk_size: u32,
    pub decompression_chunk_size: u32,
    pub max_workgroup_size: u32,
    pub enable_block_parallelism: u32,
    pub enable_split_parallelism: u32,
    pub enable_shared_memory_optimization: u32,
    pub enable_memory_alignment_optimization: u32,
    pub enable_cross_boundary_handling: u32,
    pub enable_atomic_operations: u32,
    pub enable_subgroups: u32,
    pub shared_memory_size: u32,
    pub prefetch_distance: u32,
    pub compression_level: u32,
    pub memory_pool_mb: u32,
    pub buffer_alignment: u32,
    pub enable_timestamps: u32,
    pub reserved: [u32; 16],
}

impl Default for WgpuConfig {
    fn default() -> Self {
        Self {
            compression_chunk_size: 64 * 1024,
            decompression_chunk_size: 128 * 1024,
            max_workgroup_size: 256,
            enable_block_parallelism: 1,
            enable_split_parallelism: 1,
            enable_shared_memory_optimization: 1,
            enable_memory_alignment_optimization: 1,
            enable_cross_boundary_handling: 1,
            enable_atomic_operations: 1,
            enable_subgroups: 0,
            shared_memory_size: 32768,
            prefetch_distance: 8,
            compression_level: 5,
            memory_pool_mb: 512,
            buffer_alignment: 256,
            enable_timestamps: 0,
            reserved: [0; 16],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
struct Metadata {
    total_output_bytes: u32,
    input_size_bytes: u32,
}

pub struct WgsstWgpuEngine {
    device: Arc<Device>,
    queue: Arc<Queue>,
    config: WgpuConfig,
    comp_sizing_pipeline: Arc<ComputePipeline>,
    comp_prefix_sum_pipeline: Arc<ComputePipeline>,
    comp_writing_pipeline: Arc<ComputePipeline>,
    decomp_sizing_pipeline: Arc<ComputePipeline>,
    decomp_prefix_sum_pipeline: Arc<ComputePipeline>,
    decomp_writing_pipeline: Arc<ComputePipeline>,
}

impl WgsstWgpuEngine {
    pub async fn new(config: WgpuConfig) -> Result<Self> {
        let instance = Instance::new(&InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|_| Error::Gpu(GpuError::DeviceUnavailable))?;

        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    label: Some("WGSST Device"),
                    required_features: Features::empty(),
                    required_limits: Limits::default().using_resolution(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                },
            )
            .await
            .map_err(|e| Error::DeviceRequest(e.to_string()))?;
        
        let device: Arc<Device> = Arc::new(device);
        let queue = Arc::new(queue);

        let comp_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Compression Shader"),
            source: ShaderSource::Wgsl(include_str!("shaders/compression.wgsl").into()),
        });
        let decomp_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Decompression Shader"),
            source: ShaderSource::Wgsl(include_str!("shaders/decompression.wgsl").into()),
        });

        let (comp_sizing_pipeline, comp_prefix_sum_pipeline, comp_writing_pipeline) = 
            Self::create_pipelines_for_task(&device, &comp_shader, "sizing_main", "prefix_sum_main", "compress_main")?;
        
        let (decomp_sizing_pipeline, decomp_prefix_sum_pipeline, decomp_writing_pipeline) = 
            Self::create_pipelines_for_task(&device, &decomp_shader, "sizing_main", "prefix_sum_main", "decompress_main")?;

        Ok(Self {
            device,
            queue,
            config,
            comp_sizing_pipeline: Arc::new(comp_sizing_pipeline),
            comp_prefix_sum_pipeline: Arc::new(comp_prefix_sum_pipeline),
            comp_writing_pipeline: Arc::new(comp_writing_pipeline),
            decomp_sizing_pipeline: Arc::new(decomp_sizing_pipeline),
            decomp_prefix_sum_pipeline: Arc::new(decomp_prefix_sum_pipeline),
            decomp_writing_pipeline: Arc::new(decomp_writing_pipeline),
        })
    }

    fn create_pipeline(
        device: &Device,
        shader_module: &ShaderModule,
        entry_point: &str,
        bind_group_layout: &BindGroupLayout,
        label: &str,
    ) -> Result<ComputePipeline> {
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(&format!("{} Layout", label)),
            bind_group_layouts: &[bind_group_layout],
            push_constant_ranges: &[],
        });

        Ok(device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: shader_module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        }))
    }

    fn create_pipelines_for_task(
        device: &Device,
        shader_module: &ShaderModule,
        sizing_entry: &str,
        prefix_sum_entry: &str,
        writing_entry: &str,
    ) -> Result<(ComputePipeline, ComputePipeline, ComputePipeline)> {
        let sizing_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Sizing BGL"),
            entries: &[
                bgl_entry(0, true),
                bgl_entry(2, true),
                bgl_entry(3, false),
                bgl_entry(5, false),
            ],
        });

        let prefix_sum_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Prefix Sum BGL"),
            entries: &[
                bgl_entry(3, false),
                bgl_entry(4, false),
            ],
        });

        let writing_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Writing BGL"),
            entries: &[
                bgl_entry(0, true),
                bgl_entry(1, false),
                bgl_entry(2, true),
                bgl_entry(3, false),
                bgl_entry(4, false),
                bgl_entry(5, false),
            ],
        });

        let sizing_pipeline = Self::create_pipeline(device, shader_module, sizing_entry, &sizing_bgl, &format!("{} Sizing Pipeline", sizing_entry))?;
        let prefix_sum_pipeline = Self::create_pipeline(device, shader_module, prefix_sum_entry, &prefix_sum_bgl, &format!("{} Prefix Sum Pipeline", prefix_sum_entry))?;
        let writing_pipeline = Self::create_pipeline(device, shader_module, writing_entry, &writing_bgl, &format!("{} Writing Pipeline", writing_entry))?;

        Ok((sizing_pipeline, prefix_sum_pipeline, writing_pipeline))
    }

    pub async fn compress_parallel(&self, input_data: &[u8], symbol_table: &GpuSymbolTable) -> Result<Vec<u8>> {
        self.run_pipeline(
            input_data,
            symbol_table,
            &self.comp_sizing_pipeline,
            &self.comp_prefix_sum_pipeline,
            &self.comp_writing_pipeline,
        ).await
    }

    pub async fn decompress_parallel(&self, compressed_data: &[u8], symbol_table: &GpuSymbolTable) -> Result<Vec<u8>> {
        self.run_pipeline(
            compressed_data,
            symbol_table,
            &self.decomp_sizing_pipeline,
            &self.decomp_prefix_sum_pipeline,
            &self.decomp_writing_pipeline,
        ).await
    }

    async fn run_pipeline(
        &self,
        input_data: &[u8],
        symbol_table: &GpuSymbolTable,
        sizing_pipeline: &ComputePipeline,
        prefix_sum_pipeline: &ComputePipeline,
        writing_pipeline: &ComputePipeline,
    ) -> Result<Vec<u8>> {
        use wgpu::util::DeviceExt;

        let input_size = input_data.len() as u64;
        if input_size == 0 {
            return Ok(Vec::new());
        }
        
        let num_threads = ((input_size + self.config.compression_chunk_size as u64 - 1) / self.config.compression_chunk_size as u64) as u32;
        let num_workgroups_sizing = (num_threads + self.config.max_workgroup_size - 1) / self.config.max_workgroup_size;

        let input_buffer = self.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Input Buffer"),
            contents: input_data,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        });

        let symbol_table_buffer = self.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Symbol Table Buffer"),
            contents: bytemuck::bytes_of(symbol_table),
            usage: BufferUsages::STORAGE,
        });

        let thread_lengths_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Thread Output Lengths Buffer"),
            size: (num_threads * 4) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let metadata = Metadata { total_output_bytes: 0, input_size_bytes: input_size as u32 };
        let metadata_buffer = self.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Metadata Buffer"),
            contents: bytemuck::bytes_of(&metadata),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        let sizing_bgl = sizing_pipeline.get_bind_group_layout(0);
        let sizing_bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("Sizing Bind Group"),
            layout: &sizing_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: input_buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: symbol_table_buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: thread_lengths_buffer.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: metadata_buffer.as_entire_binding() },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("Sizing Encoder") });
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("Sizing Pass"), ..Default::default() });
            cpass.set_pipeline(sizing_pipeline);
            cpass.set_bind_group(0, &sizing_bind_group, &[]);
            cpass.dispatch_workgroups(num_workgroups_sizing, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        let total_output_size = self.read_u32_from_buffer(&metadata_buffer, 0).await?;
        if total_output_size == 0 { return Ok(Vec::new()); }

        let thread_offsets_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Thread Output Offsets Buffer"),
            size: (num_threads * 4) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let num_workgroups_prefix_sum = (num_threads + self.config.max_workgroup_size - 1) / self.config.max_workgroup_size;
        let prefix_sum_bgl = prefix_sum_pipeline.get_bind_group_layout(0);
        let prefix_sum_bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("Prefix Sum Bind Group"),
            layout: &prefix_sum_bgl,
            entries: &[
                BindGroupEntry { binding: 3, resource: thread_lengths_buffer.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: thread_offsets_buffer.as_entire_binding() },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("Prefix Sum Encoder") });
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("Prefix Sum Pass"), ..Default::default() });
            cpass.set_pipeline(prefix_sum_pipeline);
            cpass.set_bind_group(0, &prefix_sum_bind_group, &[]);
            cpass.dispatch_workgroups(num_workgroups_prefix_sum, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        let aligned_output_size = crate::common::align_size(total_output_size as usize, 4) as u64;
        let output_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Final Output Buffer"),
            size: aligned_output_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let writing_bgl = writing_pipeline.get_bind_group_layout(0);
        let writing_bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("Writing Bind Group"),
            layout: &writing_bgl,
            entries: &[
                BindGroupEntry { binding: 0, resource: input_buffer.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: output_buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: symbol_table_buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: thread_lengths_buffer.as_entire_binding() },
                BindGroupEntry { binding: 4, resource: thread_offsets_buffer.as_entire_binding() },
                BindGroupEntry { binding: 5, resource: metadata_buffer.as_entire_binding() },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: Some("Writing Encoder") });
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("Writing Pass"), ..Default::default() });
            cpass.set_pipeline(writing_pipeline);
            cpass.set_bind_group(0, &writing_bind_group, &[]);
            cpass.dispatch_workgroups(num_workgroups_sizing, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        let result = self.read_buffer_to_vec(&output_buffer).await;
        result.map(|mut data| {
            data.truncate(total_output_size as usize);
            data
        })
    }

    async fn read_u32_from_buffer(&self, buffer: &Buffer, offset: u64) -> Result<u32> {
        let staging_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Staging Buffer for Readback"),
            size: 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(buffer, offset, &staging_buffer, 0, 4);
        self.queue.submit(Some(encoder.finish()));

        let buffer_slice = staging_buffer.slice(..);
        let (sender, receiver) = oneshot::channel();
        buffer_slice.map_async(MapMode::Read, move |v| { let _ = sender.send(v); });
        let _ = self.device.poll(wgpu::PollType::Wait);

        receiver.await.map_err(|_| Error::Gpu(GpuError::BufferAsync("Channel canceled".to_string())))?
            .map_err(|e| Error::Gpu(GpuError::BufferAsync(e.to_string())))?;

        let value = {
            let view = buffer_slice.get_mapped_range();
            bytemuck::cast_slice::<u8, u32>(&view)[0]
        };
        staging_buffer.unmap();
        Ok(value)
    }

    async fn read_buffer_to_vec(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        let size = buffer.size();
        let staging_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Staging Buffer for Readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging_buffer, 0, size);
        self.queue.submit(Some(encoder.finish()));

        let buffer_slice = staging_buffer.slice(..);
        let (sender, receiver) = oneshot::channel();
        buffer_slice.map_async(MapMode::Read, move |v| { let _ = sender.send(v); });
        let _ = self.device.poll(wgpu::PollType::Wait);

        receiver.await.map_err(|_| Error::Gpu(GpuError::BufferAsync("Channel canceled".to_string())))?
            .map_err(|e| Error::Gpu(GpuError::BufferAsync(e.to_string())))?;
        
        let data = buffer_slice.get_mapped_range().to_vec();
        staging_buffer.unmap();
        Ok(data)
    }
}

fn bgl_entry(binding: u32, read_only: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub struct Compressor {
    engine: WgsstWgpuEngine,
    preprocessor: Option<WgsstPreprocessor>,
    symbol_table: Option<GpuSymbolTable>,
}

impl Compressor {
    pub async fn new() -> Result<Self> {
        Self::with_config(CompressorConfig::default()).await
    }

    pub async fn with_config(config: CompressorConfig) -> Result<Self> {
        let engine = WgsstWgpuEngine::new(config.wgpu_config).await?;
        let preprocessor = if config.enable_preprocessing {
            Some(WgsstPreprocessor::with_config(config.preprocessor_config).await?)
        } else {
            None
        };
        Ok(Self { engine, preprocessor, symbol_table: None })
    }

    pub async fn with_symbol_table(config: WgpuConfig, symbol_table: GpuSymbolTable) -> Result<Self> {
        let engine = WgsstWgpuEngine::new(config).await?;
        Ok(Self {
            engine,
            preprocessor: None,
            symbol_table: Some(symbol_table),
        })
    }

    pub async fn compress(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        let symbol_table = if let Some(ref table) = self.symbol_table {
            table
        } else {
            let preprocessor = self.preprocessor.as_mut().ok_or_else(|| {
                Error::Config(crate::ConfigError::MissingParameter {
                    parameter: "preprocessor".to_string(),
                })
            })?;
            let trained_table = preprocessor.preprocess_fsst(data).await?;
            self.symbol_table = Some(trained_table);
            self.symbol_table.as_ref().unwrap()
        };
        
        let compressed_data = self.engine.compress_parallel(data, symbol_table).await?;

        let mut final_output = symbol_table.serialize();
        final_output.extend_from_slice(&compressed_data);
        
        Ok(final_output)
    }

    pub async fn decompress(&mut self, compressed: &[u8]) -> Result<Vec<u8>> {
        let symbol_table_size = std::mem::size_of::<GpuSymbolTable>();
        if compressed.len() < symbol_table_size {
            return Err(Error::Validation(ValidationError::InvalidCompressedFormat {
                reason: "Data too short to contain symbol table".to_string(),
            }));
        }

        let (table_bytes, data_bytes) = compressed.split_at(symbol_table_size);
        let symbol_table = GpuSymbolTable::deserialize(table_bytes)?;

        self.engine.decompress_parallel(data_bytes, &symbol_table).await
    }

    pub fn get_stats(&self) -> CompressionStats {
        Default::default()
    }

    pub fn reset_stats(&mut self) {}
}

pub struct ThreadSafeCompressor {
    compressor: Arc<Mutex<Compressor>>,
}

impl Clone for ThreadSafeCompressor {
    fn clone(&self) -> Self {
        Self {
            compressor: self.compressor.clone(),
        }
    }
}

impl ThreadSafeCompressor {
    pub async fn new() -> Result<Self> {
        let compressor = Compressor::new().await?;
        Ok(Self {
            compressor: Arc::new(Mutex::new(compressor)),
        })
    }

    pub async fn with_symbol_table(config: WgpuConfig, symbol_table: GpuSymbolTable) -> Result<Self> {
        let compressor = Compressor::with_symbol_table(config, symbol_table).await?;
        Ok(Self {
            compressor: Arc::new(Mutex::new(compressor)),
        })
    }

    pub async fn compress(&self, data: &[u8]) -> Result<Vec<u8>> {
        let mut compressor = self.compressor.lock().unwrap();
        compressor.compress(data).await
    }

    pub async fn decompress(&self, compressed: &[u8]) -> Result<Vec<u8>> {
        let mut compressor = self.compressor.lock().unwrap();
        compressor.decompress(compressed).await
    }

    pub async fn get_stats(&self) -> CompressionStats {
        let compressor = self.compressor.lock().unwrap();
        compressor.get_stats()
    }

    pub async fn reset_stats(&self) -> Result<()> {
        let mut compressor = self.compressor.lock().unwrap();
        compressor.reset_stats();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn setup_engine() -> Option<WgsstWgpuEngine> {
        WgsstWgpuEngine::new(WgpuConfig::default()).await.ok()
    }

    #[tokio::test]
    async fn test_engine_creation() {
        if setup_engine().await.is_some() {
        } else {
            println!("Skipping test: No suitable GPU adapter found.");
        }
    }

    #[tokio::test]
    async fn test_compressor_creation() {
        if Compressor::new().await.is_ok() {
        } else {
            println!("Skipping test: No suitable GPU adapter found.");
        }
    }
}