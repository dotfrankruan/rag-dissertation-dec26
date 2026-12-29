BEGIN;

CREATE TABLE bm25_postings AS
SELECT
    d.doc_id,
    u.lexeme AS term,
    cardinality(u.positions) AS tf
FROM documents d
CROSS JOIN LATERAL unnest(d.search_vector) AS u;

ALTER TABLE bm25_postings
ADD PRIMARY KEY (term, doc_id);

CREATE TABLE bm25_document_lengths AS
SELECT
    doc_id,
    SUM(tf) AS dl
FROM bm25_postings
GROUP BY doc_id;

ALTER TABLE bm25_document_lengths
ADD PRIMARY KEY (doc_id);

CREATE TABLE bm25_term_stats AS
SELECT
    term,
    COUNT(*) AS df
FROM bm25_postings
GROUP BY term;

ALTER TABLE bm25_term_stats
ADD PRIMARY KEY (term);

CREATE TABLE bm25_corpus_stats AS
SELECT
    COUNT(*)::double precision AS n,
    AVG(COALESCE(l.dl, 0))::double precision AS avgdl
FROM documents d
LEFT JOIN bm25_document_lengths l USING (doc_id);

COMMIT;

ANALYZE bm25_postings;
ANALYZE bm25_document_lengths;
ANALYZE bm25_term_stats;