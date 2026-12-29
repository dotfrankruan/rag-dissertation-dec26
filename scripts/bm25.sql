CREATE OR REPLACE FUNCTION bm25_search(
    query_text TEXT,
    result_limit INTEGER DEFAULT 10
)
RETURNS TABLE (
    doc_id TEXT,
    score DOUBLE PRECISION
)
LANGUAGE SQL STABLE
AS $$
    WITH terms AS (
        SELECT unnest(
            tsvector_to_array(
                to_tsvector('english', query_text)
            )
        ) AS term
    )
    SELECT
        p.doc_id,
        SUM(
            LN(1 + (s.n - t.df + 0.5)
                / (t.df + 0.5))
            *
            (p.tf * 2.2)
            /
            (p.tf + 1.2 * (
                0.25 + 0.75 * l.dl / s.avgdl
            ))
        )::double precision AS score
    FROM bm25_postings p
    JOIN terms q USING (term)
    JOIN bm25_term_stats t USING (term)
    JOIN bm25_document_lengths l USING (doc_id)
    CROSS JOIN bm25_corpus_stats s
    GROUP BY p.doc_id
    ORDER BY score DESC, p.doc_id
    LIMIT result_limit;
$$;