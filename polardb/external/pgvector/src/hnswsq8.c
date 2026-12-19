/*
 * Scalar quantization for HNSW L2 indexes. Only index values are compressed.
 * A scan may keep its original query in FP32 (asymmetric distance) or encode
 * it once for a like-for-like comparison on the same graph.
 */
#include "postgres.h"

#include <float.h>
#include <math.h>

#include "halfutils.h"
#include "hnsw.h"
#include "utils/guc.h"
#include "utils/rel.h"

#if PG_VERSION_NUM >= 160000
#include "varatt.h"
#endif

#if defined(USE_DISPATCH) && (defined(__GNUC__) || defined(__clang__))
#define SQ8_DISPATCH
#include <immintrin.h>
#endif

extern Datum vector_l2_squared_distance(PG_FUNCTION_ARGS);
extern Datum halfvec_l2_squared_distance(PG_FUNCTION_ARGS);

/* Same header as Vector. The tag is private to this index representation. */
typedef struct SQ8Vector
{
	int32		vl_len_;
	int16		dim;
	int16		tag;
	float		scale;
	float		bias;
	uint8		codes[FLEXIBLE_ARRAY_MEMBER];
}			SQ8Vector;

#define SQ8_TAG 0x5158
#define SQ8_SIZE(dim) (offsetof(SQ8Vector, codes) + (dim))

StaticAssertDecl(offsetof(SQ8Vector, tag) == offsetof(Vector, unused),
				 "SQ8 tag must match the reserved vector field");
StaticAssertDecl(offsetof(SQ8Vector, codes) == 16, "unexpected SQ8 layout");

static bool fullQuery;
static char *kernelName;

/*
 * Resolve the operator class once when building. All subsequent inserts,
 * scans and vacuum operations use the on-disk type, even after ALTER INDEX.
 */
HnswSQ8Type
HnswSQ8Choose(Relation index, HnswSupport * support, int dimensions)
{
	HnswOptions *opts = (HnswOptions *) index->rd_options;
	HnswSQ8Mode mode = opts ? opts->sq8 : HNSW_SQ8_AUTO;
	PGFunction	fn = support->procinfo->fn_addr;
	HnswSQ8Type type;
	Size		rawSize;

	if (mode == HNSW_SQ8_OFF)
		return HNSW_SQ8_NONE;

	if (fn == vector_l2_squared_distance)
	{
		type = HNSW_SQ8_VECTOR;
		rawSize = VECTOR_SIZE(dimensions);
	}
	else if (fn == halfvec_l2_squared_distance)
	{
		type = HNSW_SQ8_HALFVEC;
		rawSize = HALFVEC_SIZE(dimensions);
	}
	else
	{
		if (mode == HNSW_SQ8_ON)
			ereport(ERROR,
					(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
					 errmsg("sq8 requires vector_l2_ops or halfvec_l2_ops")));
		return HNSW_SQ8_NONE;
	}

	/* Avoid a lossy conversion when alignment would erase all savings. */
	if (mode == HNSW_SQ8_AUTO &&
		HNSW_ELEMENT_TUPLE_SIZE(SQ8_SIZE(dimensions)) >= HNSW_ELEMENT_TUPLE_SIZE(rawSize))
		return HNSW_SQ8_NONE;

	return type;
}

/* Inputs are detoasted by HnswFormIndexValue or the scan executor. */
static Vector *
AsVector(Datum value, HnswSQ8Type type)
{
	if (type == HNSW_SQ8_HALFVEC)
	{
		const HalfVector *hv = (const HalfVector *) DatumGetPointer(value);
		Vector	   *v = InitVector(hv->dim);

		for (int i = 0; i < hv->dim; i++)
			v->x[i] = HalfToFloat4(hv->x[i]);
		return v;
	}

	Assert(type == HNSW_SQ8_VECTOR);
	return (Vector *) DatumGetPointer(value);
}

Datum
HnswSQ8Encode(Datum value, HnswSQ8Type type)
{
	Vector	   *v = AsVector(value, type);
	int			dim = v->dim;
	SQ8Vector  *out = palloc(SQ8_SIZE(dim));
	float		low = v->x[0];
	float		high = low;
	double		range;

	for (int i = 1; i < dim; i++)
	{
		low = Min(low, v->x[i]);
		high = Max(high, v->x[i]);
	}

	/* Subtract in double before checking whether FP32 decoding is safe. */
	range = (double) high - low;
	SET_VARSIZE(out, SQ8_SIZE(dim));
	out->dim = dim;
	out->tag = SQ8_TAG;
	out->scale = (float) (range / 255.0);
	out->bias = low;

	/* Scalar/AVX2 tails may round the multiplication before adding bias. */
	if (unlikely(range > FLT_MAX || !isfinite(out->scale * 255.0f) ||
				 !isfinite(out->scale * 255.0f + low)))
		ereport(ERROR,
				(errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
				 errmsg("vector range is too large for SQ8"),
				 errhint("Use an HNSW index with sq8 = off.")));

	if (out->scale == 0)
		MemSet(out->codes, 0, dim);
	else
	{
		/* Double also handles tiny, nonzero scales with a large reciprocal. */
		double		invScale = 1.0 / out->scale;

		for (int i = 0; i < dim; i++)
		{
			int			code = (int) (((double) v->x[i] - low) * invScale + 0.5);

			out->codes[i] = Min(code, 255);
		}
	}

	if (type == HNSW_SQ8_HALFVEC)
		pfree(v);
	return PointerGetDatum(out);
}

Datum
HnswSQ8Query(Datum value, HnswSQ8Type type)
{
	if (fullQuery)
		return PointerGetDatum(AsVector(value, type));

	return HnswSQ8Encode(value, type);
}

/* Exactly one of full and encoded is non-NULL. The candidate is always SQ8. */
typedef float (*SQ8Kernel) (const float *full, const SQ8Vector *encoded, const SQ8Vector *node);

static inline float
ScalarTail(const float *full, const SQ8Vector *encoded, const SQ8Vector *node, int start)
{
	float		sum = 0;

	for (int i = start; i < node->dim; i++)
	{
		float		a = full ? full[i] : encoded->codes[i] * encoded->scale + encoded->bias;
		float		b = node->codes[i] * node->scale + node->bias;
		float		diff = a - b;

		sum += diff * diff;
	}
	return sum;
}

static float
DistanceScalar(const float *full, const SQ8Vector *encoded, const SQ8Vector *node)
{
	return ScalarTail(full, encoded, node, 0);
}

#ifdef SQ8_DISPATCH
#define TARGET_AVX2 __attribute__((target("avx2,fma")))

TARGET_AVX2 static inline __m256
Decode8(const SQ8Vector *v, int i)
{
	__m128i		bytes = _mm_loadl_epi64((const __m128i *) (v->codes + i));
	__m256		codes = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));

	return _mm256_fmadd_ps(codes, _mm256_set1_ps(v->scale), _mm256_set1_ps(v->bias));
}

TARGET_AVX2 static float
DistanceAVX2(const float *full, const SQ8Vector *encoded, const SQ8Vector *node)
{
	__m256		sum = _mm256_setzero_ps();
	__m128		parts;
	int			i = 0;

	for (; i + 8 <= node->dim; i += 8)
	{
		__m256		a = full ? _mm256_loadu_ps(full + i) : Decode8(encoded, i);
		__m256		diff = _mm256_sub_ps(a, Decode8(node, i));

		sum = _mm256_fmadd_ps(diff, diff, sum);
	}

	parts = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
	parts = _mm_hadd_ps(parts, parts);
	parts = _mm_hadd_ps(parts, parts);
	return _mm_cvtss_f32(parts) + ScalarTail(full, encoded, node, i);
}

#ifndef SQ8_NO_AVX512
#define TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,fma")))

TARGET_AVX512 static inline __m512
Decode16(const SQ8Vector *v, int i, __mmask16 mask)
{
	__m128i		bytes = _mm_maskz_loadu_epi8(mask, v->codes + i);
	__m512		codes = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));

	return _mm512_fmadd_ps(codes, _mm512_set1_ps(v->scale), _mm512_set1_ps(v->bias));
}

TARGET_AVX512 static float
DistanceAVX512(const float *full, const SQ8Vector *encoded, const SQ8Vector *node)
{
	__m512		sum = _mm512_setzero_ps();
	int			i = 0;

	for (; i + 16 <= node->dim; i += 16)
	{
		__m512		a = full ? _mm512_loadu_ps(full + i) : Decode16(encoded, i, 0xffff);
		__m512		diff = _mm512_sub_ps(a, Decode16(node, i, 0xffff));

		sum = _mm512_fmadd_ps(diff, diff, sum);
	}

	/* A masked byte load alone would still add bias in inactive lanes. */
	if (i < node->dim)
	{
		__mmask16	mask = (1U << (node->dim - i)) - 1;
		__m512		a = full ? _mm512_maskz_loadu_ps(mask, full + i) : Decode16(encoded, i, mask);
		__m512		diff = _mm512_maskz_sub_ps(mask, a, Decode16(node, i, mask));

		sum = _mm512_fmadd_ps(diff, diff, sum);
	}

	return _mm512_reduce_add_ps(sum);
}
#endif
#endif

static SQ8Kernel distanceKernel = DistanceScalar;

void
HnswSQ8Init(void)
{
	const char *name = "scalar";

#ifdef SQ8_DISPATCH
	if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
	{
		distanceKernel = DistanceAVX2;
		name = "avx2";
	}
#ifndef SQ8_NO_AVX512
	if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
		__builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma"))
	{
		distanceKernel = DistanceAVX512;
		name = "avx512";
	}
#endif
#endif

	DefineCustomStringVariable("hnsw.sq8_kernel", "Selected SQ8 distance kernel.",
							   NULL, &kernelName, name, PGC_INTERNAL, 0, NULL, NULL, NULL);
	DefineCustomBoolVariable("hnsw.sq8_full_query", "Keep SQ8 search queries at input precision.",
							 NULL, &fullQuery, true, PGC_USERSET, 0, NULL, NULL, NULL);
}

double
HnswSQ8Distance(Datum a, Datum b)
{
	const Vector *query = (const Vector *) DatumGetPointer(a);
	const SQ8Vector *node = (const SQ8Vector *) DatumGetPointer(b);

	if (unlikely(query->dim != node->dim))
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("different vector dimensions %d and %d", query->dim, node->dim)));
	if (unlikely(node->tag != SQ8_TAG || VARSIZE(node) != SQ8_SIZE(node->dim)))
		elog(ERROR, "invalid SQ8 index value");

	if (query->unused == SQ8_TAG && VARSIZE(query) == SQ8_SIZE(query->dim))
		return distanceKernel(NULL, (const SQ8Vector *) query, node);

	if (unlikely(query->unused != 0 || VARSIZE(query) != VECTOR_SIZE(query->dim)))
		elog(ERROR, "invalid SQ8 query value");
	return distanceKernel(query->x, NULL, node);
}
