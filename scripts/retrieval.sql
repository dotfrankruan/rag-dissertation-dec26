CREATE OR REPLACE FUNCTION dense_search(
    query_identifier TEXT,
    result_limit INTEGER DEFAULT 10
)
RETURNS TABLE (
    doc_id TEXT,
    score DOUBLE PRECISION
)
LANGUAGE SQL STABLE
AS $$
    SELECT
        d.doc_id,
        1 - (d.embedding <=> q.embedding) AS score
    FROM documents d
    CROSS JOIN query_embeddings q
    WHERE q.question_id = query_identifier
    ORDER BY score DESC, d.doc_id
    LIMIT result_limit;
$$;


CREATE OR REPLACE FUNCTION hybrid_search(
    query_text TEXT,
    query_identifier TEXT,
    result_limit INTEGER DEFAULT 10,
    candidate_limit INTEGER DEFAULT 100,
    rrf_k INTEGER DEFAULT 60
)
RETURNS TABLE (
    doc_id TEXT,
    score DOUBLE PRECISION
)
LANGUAGE SQL STABLE
AS $$
    WITH lexical AS (
        SELECT
            r.doc_id,
            ROW_NUMBER() OVER (
                ORDER BY r.score DESC, r.doc_id
            ) AS rank
        FROM bm25_search(query_text, candidate_limit) r
    ),
    dense AS (
        SELECT
            r.doc_id,
            ROW_NUMBER() OVER (
                ORDER BY r.score DESC, r.doc_id
            ) AS rank
        FROM dense_search(query_identifier, candidate_limit) r
    ),
    rankings AS (
        SELECT * FROM lexical
        UNION ALL
        SELECT * FROM dense
    )
    SELECT
        r.doc_id,
        SUM(1.0 / (rrf_k + r.rank))::double precision AS score
    FROM rankings r
    GROUP BY r.doc_id
    ORDER BY score DESC, r.doc_id
    LIMIT result_limit;
$$;