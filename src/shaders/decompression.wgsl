// ================================================================
// decompression.wgsl
// ================================================================
alias U64 = vec2<u32>;

const U64_ZERO: U64 = U64(0u, 0u);
const U64_ONE: U64 = U64(1u, 0u);
const U64_MAX: U64 = U64(0xFFFFFFFFu, 0xFFFFFFFFu);

fn U64_from_u32(low: u32) -> U64 {
    return U64(low, 0u);
}

fn U64_from_parts(low: u32, high: u32) -> U64 {
    return U64(low, high);
}

fn U64_to_u32(v: U64) -> u32 {
    return v.x;
}

fn U64_equals(a: U64, b: U64) -> bool {
    return a.x == b.x && a.y == b.y;
}

fn U64_not_equals(a: U64, b: U64) -> bool {
    return a.x != b.x || a.y != b.y;
}

fn U64_less_than(a: U64, b: U64) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn U64_greater_than(a: U64, b: U64) -> bool {
    return a.y > b.y || (a.y == b.y && a.x > b.x);
}

fn U64_less_equal(a: U64, b: U64) -> bool {
    return !U64_greater_than(a, b);
}

fn U64_greater_equal(a: U64, b: U64) -> bool {
    return !U64_less_than(a, b);
}

fn U64_and(a: U64, b: U64) -> U64 {
    return U64(a.x & b.x, a.y & b.y);
}

fn U64_or(a: U64, b: U64) -> U64 {
    return U64(a.x | b.x, a.y | b.y);
}

fn U64_xor(a: U64, b: U64) -> U64 {
    return U64(a.x ^ b.x, a.y ^ b.y);
}

fn U64_not(a: U64) -> U64 {
    return U64(~a.x, ~a.y);
}

fn U64_shl(v: U64, s: u32) -> U64 {
    let shift = s & 63u;
    if (shift == 0u) { return v; }
    if (shift >= 32u) { return U64(0u, v.x << (shift - 32u)); }
    return U64(v.x << shift, (v.y << shift) | (v.x >> (32u - shift)));
}

fn U64_shr(v: U64, s: u32) -> U64 {
    let shift = s & 63u;
    if (shift == 0u) { return v; }
    if (shift >= 32u) { return U64(v.y >> (shift - 32u), 0u); }
    return U64((v.x >> shift) | (v.y << (32u - shift)), v.y >> shift);
}

fn U64_add(a: U64, b: U64) -> U64 {
    let low_sum = a.x + b.x;
    let carry = select(0u, 1u, low_sum < a.x);
    let high_sum = a.y + b.y + carry;
    return U64(low_sum, high_sum);
}

fn U64_sub(a: U64, b: U64) -> U64 {
    let low_diff = a.x - b.x;
    let borrow = select(0u, 1u, a.x < b.x);
    let high_diff = a.y - b.y - borrow;
    return U64(low_diff, high_diff);
}

const WORKGROUP_SIZE: u32 = 256u;
const MAX_SYMBOL_TABLE_SIZE: u32 = 255u;
const ESCAPE_CODE: u32 = 255u;
const SHARED_MEM_PER_THREAD_BYTES: u32 = 128u;
const SHARED_MEM_SIZE_U32: u32 = (WORKGROUP_SIZE * SHARED_MEM_PER_THREAD_BYTES) / 4u;

struct DecodeEntry {
    symbol_data: U64,
    length: u32,
    _padding1: u32,
    _padding2: u32,
    _padding3: u32,
}

struct GpuDecodeTable {
    symbols: array<DecodeEntry, MAX_SYMBOL_TABLE_SIZE>,
    active_symbol_count: u32,
}

struct Metadata {
    total_output_bytes: atomic<u32>,
    input_size_bytes: u32,
}

struct MatchResult {
    symbol_data: U64,
    length: u32,
}

@group(0) @binding(0) var<storage, read> compressed_data: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> symbol_table: GpuDecodeTable;
@group(0) @binding(3) var<storage, read_write> thread_output_lengths: array<u32>;
@group(0) @binding(4) var<storage, read_write> thread_output_offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> metadata: Metadata;

var<workgroup> partial_results: array<u32, WORKGROUP_SIZE>;
var<workgroup> shared_cache: array<u32, SHARED_MEM_SIZE_U32>;

fn read_byte_global(byte_pos: u32) -> u32 {
    let u32_idx = byte_pos / 4u;
    let byte_in_u32 = byte_pos % 4u;
    return (compressed_data[u32_idx] >> (byte_in_u32 * 8u)) & 0xFFu;
}

fn get_symbol_from_code(code: u32) -> MatchResult {
    if (code >= symbol_table.active_symbol_count) {
        return MatchResult(U64_ZERO, 0u);
    }
    let entry = symbol_table.symbols[code];
    return MatchResult(entry.symbol_data, entry.length);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn sizing_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let thread_idx = global_id.x;
    let total_threads = arrayLength(&thread_output_lengths);
    let data_size_bytes = metadata.input_size_bytes;

    if (thread_idx >= total_threads) {
        return;
    }

    let bytes_per_thread = (data_size_bytes + total_threads - 1u) / total_threads;
    let my_start_pos = thread_idx * bytes_per_thread;
    let my_end_pos = min(my_start_pos + bytes_per_thread, data_size_bytes);

    var current_pos = my_start_pos;
    var output_len_bytes = 0u;

    while (current_pos < my_end_pos) {
        let code = read_byte_global(current_pos);
        current_pos = current_pos + 1u;

        if (code == ESCAPE_CODE) {
            output_len_bytes = output_len_bytes + 1u;
            if (current_pos < my_end_pos) {
                current_pos = current_pos + 1u;
            }
        } else {
            let symbol_info = get_symbol_from_code(code);
            output_len_bytes = output_len_bytes + symbol_info.length;
        }
    }

    thread_output_lengths[thread_idx] = output_len_bytes;
    atomicAdd(&metadata.total_output_bytes, output_len_bytes);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn prefix_sum_main(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>) {
    let local_idx = local_id.x;
    let num_elements = arrayLength(&thread_output_lengths);
    let block_offset = workgroup_id.x * WORKGROUP_SIZE;

    var block_sum = 0u;
    if (workgroup_id.x > 0u) {
        block_sum = thread_output_offsets[block_offset - 1u];
    }

    let load_idx = block_offset + local_idx;
    if (load_idx < num_elements) {
        partial_results[local_idx] = thread_output_lengths[load_idx];
    } else {
        partial_results[local_idx] = 0u;
    }
    workgroupBarrier();

    for (var d = 1u; d < WORKGROUP_SIZE; d = d * 2u) {
        let val = select(0u, partial_results[local_idx - d], local_idx >= d);
        workgroupBarrier();
        partial_results[local_idx] = partial_results[local_idx] + val;
        workgroupBarrier();
    }

    let write_idx = block_offset + local_idx;
    if (write_idx < num_elements) {
        var offset = block_sum;
        if (local_idx > 0u) {
            offset = offset + partial_results[local_idx - 1u];
        }
        thread_output_offsets[write_idx] = offset;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn decompress_main(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(workgroup_id) workgroup_id: vec3<u32>) {
    let thread_idx = global_id.x;
    let local_idx = local_id.x;
    let total_threads = arrayLength(&thread_output_lengths);
    let data_size_bytes = metadata.input_size_bytes;

    if (thread_idx >= total_threads) {
        return;
    }

    let bytes_per_thread = (data_size_bytes + total_threads - 1u) / total_threads;
    let my_start_pos = thread_idx * bytes_per_thread;
    let my_end_pos = min(my_start_pos + bytes_per_thread, data_size_bytes);

    var current_pos = my_start_pos;
    var output_pos = thread_output_offsets[thread_idx];

    while (current_pos < my_end_pos) {
        let code = read_byte_global(current_pos);
        current_pos = current_pos + 1u;

        var symbol_data: U64;
        var symbol_len: u32;

        if (code == ESCAPE_CODE) {
            if (current_pos < data_size_bytes) {
                symbol_data = U64_from_u32(read_byte_global(current_pos));
                symbol_len = 1u;
                current_pos = current_pos + 1u;
            } else {
                symbol_len = 0u;
            }
        } else {
            let symbol_info = get_symbol_from_code(code);
            symbol_data = symbol_info.symbol_data;
            symbol_len = symbol_info.length;
        }

        if (symbol_len > 0u) {
            let out_u32_idx = output_pos / 4u;
            let out_byte_in_u32 = output_pos % 4u;

            if (out_byte_in_u32 == 0u && symbol_len >= 4u) {
                if (symbol_len >= 8u) {
                    atomicStore(&output_data[out_u32_idx], symbol_data.x);
                    atomicStore(&output_data[out_u32_idx + 1u], symbol_data.y);
                } else {
                    atomicStore(&output_data[out_u32_idx], symbol_data.x);
                }
            } else {
                for (var j = 0u; j < symbol_len; j = j + 1u) {
                    let byte_val = U64_to_u32(U64_shr(symbol_data, j * 8u)) & 0xFFu;
                    let write_byte_pos = output_pos + j;
                    let write_u32_idx = write_byte_pos / 4u;
                    let write_byte_in_u32 = write_byte_pos % 4u;
                    let shift = write_byte_in_u32 * 8u;
                    atomicOr(&output_data[write_u32_idx], byte_val << shift);
                }
            }
            output_pos = output_pos + symbol_len;
        }
    }
}