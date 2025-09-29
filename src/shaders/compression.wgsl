// ================================================================
// compression.wgsl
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

const HASH_TABLE_SIZE: u32 = 4096u;
const WORKGROUP_SIZE: u32 = 256u;
const ESCAPE_CODE: u32 = 255u;
const BLOCK_SIZE_BYTES: u32 = 4096u;
const BLOCK_SIZE_U32: u32 = 1024u;
const OUTPUT_CACHE_SIZE_U32: u32 = 2048u;

struct GpuSymbolTableEntry {
    symbol_data: U64,
    mask: U64,
    code_and_len: u32,
    _padding: u32,
}

struct GpuSymbolTable {
    hash_table: array<GpuSymbolTableEntry, HASH_TABLE_SIZE>,
    short_codes: array<u32, 65536u>,
    active_symbol_count: u32,
    version: u32,
    reserved: array<u32, 14>,
}

struct Metadata {
    total_output_bytes: atomic<u32>,
    input_size_bytes: u32,
}

struct MatchResult {
    code: u32,
    length: u32,
    output_size: u32,
}

@group(0) @binding(0) var<storage, read> input_data: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<u32>;
@group(0) @binding(2) var<storage, read> symbol_table: GpuSymbolTable;
@group(0) @binding(3) var<storage, read_write> thread_output_lengths: array<u32>;
@group(0) @binding(4) var<storage, read_write> thread_output_offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> metadata: Metadata;

var<workgroup> input_cache: array<u32, BLOCK_SIZE_U32>;
var<workgroup> output_cache: array<u32, OUTPUT_CACHE_SIZE_U32>;
var<workgroup> partial_results: array<u32, WORKGROUP_SIZE>;

fn fsst_hash(val: u32) -> u32 {
    let prime = 2971215073u;
    let temp = val * prime;
    return (temp ^ (temp >> 15u)) & (HASH_TABLE_SIZE - 1u);
}

fn find_longest_symbol(pos: u32, remaining_bytes: u32) -> MatchResult {
    if (remaining_bytes == 0u) {
        return MatchResult(0u, 0u, 0u);
    }

    var word: U64;
    if (pos + 7u >= remaining_bytes) {
        var bytes: array<u32, 8>;
        for (var i = 0u; i < 8u; i = i + 1u) {
            if (pos + i < remaining_bytes) {
                let u32_idx = (pos + i) / 4u;
                let byte_in_u32 = (pos + i) % 4u;
                bytes[i] = (input_cache[u32_idx] >> (byte_in_u32 * 8u)) & 0xFFu;
            } else {
                bytes[i] = 0u;
            }
        }
        word = U64(
            bytes[0] | (bytes[1] << 8u) | (bytes[2] << 16u) | (bytes[3] << 24u),
            bytes[4] | (bytes[5] << 8u) | (bytes[6] << 16u) | (bytes[7] << 24u)
        );
    } else {
        let u32_idx_0 = pos / 4u;
        let byte_offset_in_u32 = pos % 4u;
        let dword0 = input_cache[u32_idx_0];
        let dword1 = input_cache[u32_idx_0 + 1u];
        let low = (dword0 >> (byte_offset_in_u32 * 8u)) | (dword1 << (32u - byte_offset_in_u32 * 8u));
        var high: u32;
        if (byte_offset_in_u32 == 0u) {
            high = dword1;
        } else {
            let dword2 = input_cache[u32_idx_0 + 2u];
            high = (dword1 >> (byte_offset_in_u32 * 8u)) | (dword2 << (32u - byte_offset_in_u32 * 8u));
        }
        word = U64(low, high);
    }

    if (remaining_bytes >= 3u) {
        let hash_key = word.x & 0xFFFFFFu;
        let hash_idx = fsst_hash(hash_key);
        let entry = symbol_table.hash_table[hash_idx];
        if (U64_equals(U64_and(word, entry.mask), entry.symbol_data)) {
            let len = (entry.code_and_len >> 16u) & 0xFFu;
            if (len > 0u && len <= remaining_bytes) {
                let code = entry.code_and_len & 0xFFFFu;
                return MatchResult(code, len, 1u);
            }
        }
    }
    
    if (remaining_bytes >= 2u) {
        let short_code_key = word.x & 0xFFFFu;
        let short_code_entry = symbol_table.short_codes[short_code_key];
        let len = (short_code_entry >> 16u) & 0xFFu;
        if (len == 2u) {
            let code = short_code_entry & 0xFFFFu;
            return MatchResult(code, 2u, 1u);
        }
    }
    
    if (remaining_bytes >= 1u) {
        let short_code_key = word.x & 0xFFu;
        let short_code_entry = symbol_table.short_codes[short_code_key];
        let len = (short_code_entry >> 16u) & 0xFFu;
        if (len == 1u) {
            let code = short_code_entry & 0xFFFFu;
            return MatchResult(code, 1u, 1u);
        }
    }

    let u32_idx = pos / 4u;
    let byte_in_u32 = pos % 4u;
    let byte_val = (input_cache[u32_idx] >> (byte_in_u32 * 8u)) & 0xFFu;
    return MatchResult(byte_val, 1u, 2u);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn sizing_main(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(workgroup_id) workgroup_id: vec3<u32>) {
    let local_idx = local_id.x;
    let workgroup_idx = workgroup_id.x;
    let data_size_bytes = metadata.input_size_bytes;
    let num_workgroups = (data_size_bytes + BLOCK_SIZE_BYTES - 1u) / BLOCK_SIZE_BYTES;

    if (workgroup_idx >= num_workgroups) {
        return;
    }

    let block_start_byte = workgroup_idx * BLOCK_SIZE_BYTES;
    let bytes_in_block = min(BLOCK_SIZE_BYTES, data_size_bytes - block_start_byte);

    for (var i = local_idx; i < BLOCK_SIZE_U32; i = i + WORKGROUP_SIZE) {
        let global_read_idx = block_start_byte / 4u + i;
        if (global_read_idx * 4u < data_size_bytes) {
            input_cache[i] = input_data[global_read_idx];
        } else {
            input_cache[i] = 0u;
        }
    }
    workgroupBarrier();

    let bytes_per_thread = (bytes_in_block + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
    let my_start_pos = local_idx * bytes_per_thread;
    let my_end_pos = min(my_start_pos + bytes_per_thread, bytes_in_block);

    var current_pos = my_start_pos;
    var output_len_bytes = 0u;

    while (current_pos < my_end_pos) {
        let remaining = my_end_pos - current_pos;
        let match_result = find_longest_symbol(current_pos, remaining);
        if (match_result.length == 0u) {
            break;
        }
        output_len_bytes = output_len_bytes + match_result.output_size;
        current_pos = current_pos + match_result.length;
    }

    partial_results[local_idx] = output_len_bytes;
    workgroupBarrier();

    for (var d = WORKGROUP_SIZE / 2u; d > 0u; d = d / 2u) {
        if (local_idx < d) {
            partial_results[local_idx] = partial_results[local_idx] + partial_results[local_idx + d];
        }
        workgroupBarrier();
    }

    if (local_idx == 0u) {
        let total_block_length = partial_results[0];
        thread_output_lengths[workgroup_idx] = total_block_length;
        atomicAdd(&metadata.total_output_bytes, total_block_length);
    }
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
fn compress_main(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(workgroup_id) workgroup_id: vec3<u32>) {
    let local_idx = local_id.x;
    let workgroup_idx = workgroup_id.x;
    let data_size_bytes = metadata.input_size_bytes;
    let num_workgroups = (data_size_bytes + BLOCK_SIZE_BYTES - 1u) / BLOCK_SIZE_BYTES;

    if (workgroup_idx >= num_workgroups) {
        return;
    }

    let block_start_byte = workgroup_idx * BLOCK_SIZE_BYTES;
    let bytes_in_block = min(BLOCK_SIZE_BYTES, data_size_bytes - block_start_byte);

    for (var i = local_idx; i < BLOCK_SIZE_U32; i = i + WORKGROUP_SIZE) {
        let global_read_idx = block_start_byte / 4u + i;
        if (global_read_idx * 4u < data_size_bytes) {
            input_cache[i] = input_data[global_read_idx];
        } else {
            input_cache[i] = 0u;
        }
    }
    workgroupBarrier();

    let bytes_per_thread = (bytes_in_block + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
    let my_start_pos = local_idx * bytes_per_thread;
    let my_end_pos = min(my_start_pos + bytes_per_thread, bytes_in_block);

    var current_pos = my_start_pos;
    var my_output_len = 0u;
    while (current_pos < my_end_pos) {
        let remaining = my_end_pos - current_pos;
        let match_result = find_longest_symbol(current_pos, remaining);
        my_output_len = my_output_len + match_result.output_size;
        current_pos = current_pos + match_result.length;
    }
    partial_results[local_idx] = my_output_len;
    workgroupBarrier();

    for (var d = 1u; d < WORKGROUP_SIZE; d = d * 2u) {
        let val = select(0u, partial_results[local_idx - d], local_idx >= d);
        workgroupBarrier();
        partial_results[local_idx] = partial_results[local_idx] + val;
        workgroupBarrier();
    }

    var my_output_offset_in_block = 0u;
    if (local_idx > 0u) {
        my_output_offset_in_block = partial_results[local_idx - 1u];
    }
    workgroupBarrier();

    current_pos = my_start_pos;
    var current_output_pos = my_output_offset_in_block;
    while (current_pos < my_end_pos) {
        let remaining = my_end_pos - current_pos;
        let match_result = find_longest_symbol(current_pos, remaining);
        
        let u32_idx = current_output_pos / 4u;
        let byte_in_u32 = current_output_pos % 4u;
        let shift = byte_in_u32 * 8u;

        if (match_result.output_size == 1u) {
            output_cache[u32_idx] = output_cache[u32_idx] | ((match_result.code & 0xFFu) << shift);
        } else {
            output_cache[u32_idx] = output_cache[u32_idx] | (ESCAPE_CODE << shift);
            let next_byte_pos = current_output_pos + 1u;
            let next_u32_idx = next_byte_pos / 4u;
            let next_byte_in_u32 = next_byte_pos % 4u;
            output_cache[next_u32_idx] = output_cache[next_u32_idx] | ((match_result.code & 0xFFu) << (next_byte_in_u32 * 8u));
        }
        current_output_pos = current_output_pos + match_result.output_size;
        current_pos = current_pos + match_result.length;
    }
    workgroupBarrier();

    let global_output_offset = thread_output_offsets[workgroup_idx];
    let total_block_output_size = partial_results[WORKGROUP_SIZE - 1u];
    let total_block_output_u32s = (total_block_output_size + 3u) / 4u;

    for (var i = local_idx; i < total_block_output_u32s; i = i + WORKGROUP_SIZE) {
        output_data[global_output_offset / 4u + i] = output_cache[i];
    }
}