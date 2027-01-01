/* Builds BareMetal.LLM's A8 compute kernels with nir_builder and writes them as files. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"
#include "g9p_compile.h"
#include "g5p_usc.h"
extern bool g5p_usc_g4p;
static nir_def *buf(nir_builder *b, unsigned i)
{
   return nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, 0), .desc_set = 0, .binding = i,
      .desc_type = nir_descriptor_type_storage_buffer, .resource_type = nir_resource_type_read_write_storage_buffer);
}
static void k_store(nir_builder *b)
{
   nir_def *x = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_store_ssbo(b, nir_iadd_imm(b, x, 0x1000), buf(b, 0), nir_ishl_imm(b, x, 2), .align_mul = 4, .write_mask = 1);
}
static void k_add(nir_builder *b)
{
   nir_def *x = nir_channel(b, nir_load_global_invocation_id(b, 32), 0), *o = nir_ishl_imm(b, x, 2);
   nir_def *p = nir_load_ssbo(b, 1, 32, buf(b, 0), o, .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   nir_def *q = nir_load_ssbo(b, 1, 32, buf(b, 1), o, .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   nir_store_ssbo(b, nir_fadd(b, p, q), buf(b, 2), o, .align_mul = 4, .write_mask = 1);
}
static nir_def *load(nir_builder *b, unsigned i, unsigned n, nir_def *at)
{
   return nir_load_ssbo(b, n, 32, buf(b, i), at, .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
}
/*
 * Q4_0r4 rows times Q8_0 columns. One lane has one group of four rows. A block is 18 dwords: four f16
 * scales, then 16 bytes of nibbles per row. Two weights lie 16 bits apart in a word & 0x000f000f; times
 * x[j + 2] | x[j] << 16 (signed), the high half is the sum of both products and the low half never carries
 * into it for 8 of them.
 * Buffers: 0 weights, 1 activations (per token and block 16 words of pairs), 2 per token and block {scale as
 * f32, two sums to begin with, -}: they round and take 8 off each weight; 3 results (f32, [token][row]), 4 {blocks, first group, rows of the result, 0x000f000f}.
 */
/* A half float as f32 times one multiply: the exponent moves by 2^112. Below 2^-14 it gives 0. */
static nir_def *half_float(nir_builder *b, nir_def *two, bool high, nir_def *magic)
{
   nir_def *sign = nir_iand_imm(b, high ? two : nir_ishl_imm(b, two, 16), 0x80000000);
   nir_def *rest = high ? nir_iand_imm(b, nir_ushr_imm(b, two, 3), 0x0fffe000) : nir_iand_imm(b, nir_ishl_imm(b, two, 13), 0x0fffe000);
   return nir_ior(b, sign, nir_fmul(b, rest, magic));
}
/* Four rows of Q4_0r4 by one token's Q8 row, in half blocks, so that all of it fits in the 31 fast registers. */
static void k_mul1(nir_builder *b)
{
   nir_def *lane = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *par = load(b, 4, 4, nir_imm_int(b, 0));
   nir_def *blocks = nir_channel(b, par, 0), *mask = nir_channel(b, par, 3);
   nir_def *magic = nir_imm_int(b, 0x77800000);
   nir_def *w0 = nir_imul(b, nir_iadd(b, lane, nir_channel(b, par, 1)), nir_imul_imm(b, blocks, 72));
   nir_def *stop = nir_ishl_imm(b, blocks, 6);
   nir_variable *xp = nir_local_variable_create(b->impl, glsl_uint_type(), "xp");
   nir_variable *wp = nir_local_variable_create(b->impl, glsl_uint_type(), "wp");
   nir_variable *sum[4];
   nir_store_var(b, xp, nir_imm_int(b, 0), 1);
   nir_store_var(b, wp, w0, 1);
   for (unsigned r = 0; r < 4; r++) {
      sum[r] = nir_local_variable_create(b->impl, glsl_float_type(), "s");
      nir_store_var(b, sum[r], nir_imm_float(b, 0), 1);
   }
   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, xp), *at = nir_load_var(b, wp);
      nir_push_if(b, nir_uge(b, i, stop));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
      nir_def *half[4], *xs = NULL;
      for (unsigned h = 0; h < 2; h++) {
         if (!h) xs = load(b, 2, 4, nir_ushr_imm(b, i, 2));
         nir_def *x[2] = { load(b, 1, 4, nir_iadd_imm(b, i, 32 * h)), load(b, 1, 4, nir_iadd_imm(b, i, 32 * h + 16)) };
         nir_def *ahead = load(b, 0, 2, nir_iadd_imm(b, at, 8 + 8 * h));
         nir_def *sc = h ? load(b, 0, 2, at) : NULL;
         for (unsigned r = 0; r < 4; r++) {
            nir_def *w = ahead, *acc = nir_channel(b, xs, 1 + h);
            ahead = r < 3 ? load(b, 0, 2, nir_iadd_imm(b, at, 24 + 16 * r + 8 * h)) : NULL;
            for (unsigned q = 0; q < 2; q++)
               for (unsigned k = 0; k < 4; k++) {
                  nir_def *v = nir_channel(b, w, q);
                  v = nir_iand(b, k ? nir_ushr_imm(b, v, 4 * k) : v, mask);
                  acc = nir_iadd(b, acc, nir_imul(b, v, nir_channel(b, x[q], k)));
               }
            acc = nir_ishr_imm(b, acc, 16);
            if (!h) { half[r] = acc; continue; }
            nir_def *f = half_float(b, nir_channel(b, sc, r / 2), r & 1, magic);
            nir_def *v = nir_fmul(b, nir_i2f32(b, nir_iadd(b, half[r], acc)), nir_fmul(b, f, nir_channel(b, xs, 0)));
            nir_store_var(b, sum[r], nir_fadd(b, nir_load_var(b, sum[r]), v), 1);
         }
      }
      nir_store_var(b, xp, nir_iadd_imm(b, i, 64), 1);
      nir_store_var(b, wp, nir_iadd_imm(b, at, 72), 1);
   }
   nir_pop_loop(b, loop);
   nir_def *v[4];
   for (unsigned r = 0; r < 4; r++) v[r] = nir_load_var(b, sum[r]);
   nir_store_ssbo(b, nir_vec(b, v, 4), buf(b, 3), nir_ishl_imm(b, lane, 4), .align_mul = 4, .write_mask = 15);
}

static const struct { const char *name; void (*make)(nir_builder *); unsigned x; } kernels[] = {
   { "store", k_store, 32 }, { "add", k_add, 32 }, { "mul1", k_mul1, 32 },
};
int main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   g5p_usc_g4p = true;
   int bad = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(kernels); i++) {
      void *mem = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, g9p_nir_options(), "%s", kernels[i].name);
      b.shader->info.workgroup_size[0] = kernels[i].x;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      kernels[i].make(&b);
      struct g9p_shader s;
      if (!g9p_a9_compile_compute(b.shader, &s, mem)) { printf("%s: REFUSED %s\n", kernels[i].name, s.a9_refusal); bad = 1; continue; }
      printf("%s: %u bytes regs=%u bank1=%u wgid=%d z=%d local=%u barriers=%d fence=%d bodyless=%d buffers=", kernels[i].name, s.code_size,
             s.num_regs, s.a9_bank1_regs, s.uses_workgroup_id, s.a9_wgid_z, s.a9_local_dwords, s.a9_has_barriers, s.a9_device_fence, s.a9_bodyless);
      for (unsigned k = 0; k < s.num_buffers; k++) printf("%u:%u ", s.buffers[k].set, s.buffers[k].binding);
      printf("\n");
      if (argc > 1) { char p[512]; snprintf(p, sizeof(p), "%s/%s.usc", argv[1], kernels[i].name); FILE *f = fopen(p, "wb"); fwrite(s.code, 1, s.code_size, f); fclose(f); }
      ralloc_free(mem);
   }
   return bad;
}
