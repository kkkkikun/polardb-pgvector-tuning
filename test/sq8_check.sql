-- Run with psql -X -f test/sq8_check.sql in a test database with vector loaded.
\set ON_ERROR_STOP on
BEGIN;
SET LOCAL enable_seqscan = off;
SET LOCAL max_parallel_maintenance_workers = 0;
SELECT '[1]'::vector;
SHOW hnsw.sq8_kernel;

-- The middle coordinate rounds down in the compressed query. The first
-- coordinate of row 2 is its bias, so it remains near 0.4 after compression.
DO $test$
DECLARE
    kind text;
    d int;
    q real[];
    chosen int;
    stmt text;
    plan json;
BEGIN
    FOREACH kind IN ARRAY ARRAY['vector', 'halfvec'] LOOP
        FOREACH d IN ARRAY ARRAY[3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 128, 200, 201] LOOP
            EXECUTE format('CREATE TEMP TABLE vals (id int, v %I(%s))', kind, d);
            EXECUTE 'INSERT INTO vals VALUES (1, $1), (2, $2)'
                USING ARRAY[0,0]::real[] || array_fill(255::real, ARRAY[d-2]),
                      ARRAY[0.4,0.4]::real[] || array_fill(255::real, ARRAY[d-2]);
            EXECUTE format('CREATE INDEX vals_hnsw ON vals USING hnsw (v %I) WITH (sq8=on)',
                           kind || '_l2_ops');
            -- Nonconstant tails, constant nodes and post-build writes.
            EXECUTE 'INSERT INTO vals VALUES (3, $1)' USING array_fill(12::real, ARRAY[d]);
            q := ARRAY[0,0.49]::real[] || array_fill(255::real, ARRAY[d-2]);
            stmt := format('SELECT id FROM vals ORDER BY v <-> $1::%I LIMIT 1', kind);
            EXECUTE 'EXPLAIN (FORMAT JSON) ' || stmt INTO plan USING q;
            IF plan::text NOT LIKE '%vals_hnsw%' THEN
                RAISE EXCEPTION 'HNSW plan missing for %(%)', kind, d;
            END IF;
            SET LOCAL hnsw.sq8_full_query = on;
            EXECUTE stmt INTO chosen USING q;
            IF chosen IS DISTINCT FROM 2 THEN
                RAISE EXCEPTION 'full query on %(%) chose %', kind, d, chosen;
            END IF;
            SET LOCAL hnsw.sq8_full_query = off;
            EXECUTE stmt INTO chosen USING q;
            IF chosen IS DISTINCT FROM 1 THEN
                RAISE EXCEPTION 'compressed query on %(%) chose %', kind, d, chosen;
            END IF;
            EXECUTE stmt INTO chosen USING array_fill(12::real, ARRAY[d]);
            IF chosen IS DISTINCT FROM 3 THEN
                RAISE EXCEPTION 'constant query on %(%) chose %', kind, d, chosen;
            END IF;
            BEGIN
                EXECUTE stmt INTO chosen USING ARRAY[1,2]::real[];
                RAISE EXCEPTION 'dimension mismatch silently accepted';
            EXCEPTION WHEN data_exception THEN
                NULL;
            END;
            DROP TABLE vals;
        END LOOP;
    END LOOP;
END
$test$;

-- ALTER changes build policy only. Inserts must not mix representations.
CREATE TEMP TABLE alter_test (id int, v vector(3));
INSERT INTO alter_test VALUES (1, '[0,0,255]'), (2, '[0.4,0.4,255]');
CREATE INDEX alter_hnsw ON alter_test USING hnsw (v vector_l2_ops) WITH (sq8=on);
ALTER INDEX alter_hnsw SET (sq8=off);
INSERT INTO alter_test VALUES (3, '[80,80,80]');
SET LOCAL hnsw.sq8_full_query = off;
DO $test$
BEGIN
    IF (SELECT id FROM alter_test ORDER BY v <-> '[0,0.49,255]' LIMIT 1) IS DISTINCT FROM 1 THEN
        RAISE EXCEPTION 'ALTER changed the stored representation';
    END IF;
    BEGIN
        CREATE INDEX bad ON alter_test USING hnsw (v vector_cosine_ops) WITH (sq8=on);
        RAISE EXCEPTION 'sq8 accepted an incompatible operator class';
    EXCEPTION WHEN feature_not_supported THEN
        NULL;
    END;
END
$test$;
REINDEX INDEX alter_hnsw;
DO $test$
BEGIN
    IF (SELECT id FROM alter_test ORDER BY v <-> '[0,0.49,255]' LIMIT 1) IS DISTINCT FROM 2 THEN
        RAISE EXCEPTION 'REINDEX did not apply sq8=off';
    END IF;
END
$test$;
ROLLBACK;
\echo SQ8 checks passed
