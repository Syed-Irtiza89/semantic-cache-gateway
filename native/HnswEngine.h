#pragma once
#ifdef _WIN32
  #define HNSW_API __declspec(dllexport)
#else
  #define HNSW_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

HNSW_API int HnswEngine_Init(void);
HNSW_API int EmbedText(const char* text, float* out, int dim);
HNSW_API int SearchNearestNeighbor(const float* queryVector, float threshold);
HNSW_API int SearchNearestNeighborEx(
    const char* tenantId,
    const float* queryVector,
    int dim,
    float threshold,
    const unsigned long long* aclIds,
    int aclLen,
    char* completionOut,
    int completionCap,
    float* similarityOut);

/** Legacy upsert (deps default to doc:native). */
HNSW_API int UpsertCachedResponse(
    const char* tenantId,
    const float* queryVector,
    int dim,
    const char* completion,
    const unsigned long long* aclIds,
    int aclLen);

/**
 * Full upsert. dependencyIdsPacked is a\0b\0\0 (double-NUL terminated).
 * liveOut may be null. Returns opaque id (>=0) or -1.
 */
HNSW_API int UpsertCachedResponseEx(
    const char* tenantId,
    const float* queryVector,
    int dim,
    const char* query,
    const char* completion,
    const unsigned long long* aclIds,
    int aclLen,
    const char* dependencyIdsPacked,
    unsigned long long generation,
    const char* semanticKey,
    const char* entryId,
    unsigned int* liveOut);

/** Returns tombstoned count (>=0). */
HNSW_API int InvalidateByDeps(
    const char* tenantId,
    const char* dependencyIdsPacked,
    unsigned long long newGeneration,
    int flushTenant,
    float* tombstoneRatioOut,
    int* compactRecommendedOut);

/** Returns 0 when compact ran, -1 when skipped/failed. */
HNSW_API int CompactTenant(
    const char* tenantId,
    int force,
    unsigned int* entriesBeforeOut,
    unsigned int* entriesAfterOut,
    unsigned long long* durationNsOut);

/** Writes JSON stats into jsonOut. Returns 0 on success. */
HNSW_API int GetStatsJson(
    const char* tenantId,
    char* jsonOut,
    int jsonCap);

HNSW_API void HnswEngine_FreeString(char* ptr);

#ifdef __cplusplus
}
#endif
