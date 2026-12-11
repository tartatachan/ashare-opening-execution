-- Prices are compared in integer RMB cents. The book consumes only verified rows.
-- high_limit and low_limit are nullable; never replace these with the daily high/low.
WITH quotes AS (
  SELECT p.date,p.code,p.open AS raw_open,p.bound_status AS original_status,
    p.bar_present,p.tradestatus,p.preclose,p.out_date,
    p.high_limit AS hf_up,p.low_limit AS hf_down,
    r.rq_open,r.rq_ref,r.rq_up,r.rq_down,
    r.code IS NOT NULL AS has_rq,
    round(p.open * 100)::bigint AS op,
    round(r.rq_open * 100)::bigint AS ro,
    round(r.rq_ref * 100)::bigint AS rr,
    round(p.preclose * 100)::bigint AS br,
    round(r.rq_up * 100)::bigint AS ru,
    round(r.rq_down * 100)::bigint AS rd,
    round(p.high_limit * 100)::bigint AS hu,
    round(p.low_limit * 100)::bigint AS hd
  FROM panel AS p LEFT JOIN rq AS r USING(code,date)
), quality AS (
  SELECT *, CASE
    WHEN NOT has_rq THEN 'no_rq_row'
    WHEN op IS NULL OR op <= 0 THEN 'base_open_missing'
    WHEN ro IS NULL OR ro <= 0 THEN 'rq_open_missing'
    WHEN abs(rq_open * 100 - ro)>0.01 THEN 'rq_off_tick'
    WHEN op <> ro THEN 'open_disagreement'
    WHEN ru IS NULL OR rd IS NULL OR rd<=0 OR ru<=rd THEN 'rq_bounds_absent'
    WHEN abs(rq_up * 100-ru)>0.01 OR abs(rq_down * 100-rd)>0.01 THEN 'rq_off_tick'
    WHEN rr IS NULL OR br IS NULL OR rr<>br OR rr<=0 THEN 'reference_disagreement'
    WHEN rd>rr OR ru<rr OR rd*2<rr OR ru*2>rr*3 THEN 'rq_nonstandard_band'
    WHEN op NOT BETWEEN rd AND ru THEN 'rq_outside_band'
    ELSE 'rq_supported'
  END AS rq_status,
  -- Omit one-sided metadata and obvious no-limit sentinels from source-vs-source comparisons.
  hd>0 AND hu>hd AND br>0 AND hd<=br AND hu>=br AND hd*2>=br AND hu*2<=br*3 AS hf_plausible,
  original_status='known' AS old_known
  FROM quotes
), verdict AS (
  SELECT *, CASE
    WHEN NOT bar_present OR tradestatus IS NULL THEN 'missing_status'
    WHEN tradestatus=0 THEN 'suspended'
    WHEN tradestatus<>1 THEN 'unknown_status'
    WHEN rq_status='rq_supported' AND hf_plausible AND (ru<>hu OR rd<>hd) THEN 'bounds_disagreement'
    WHEN rq_status='rq_supported' AND hu IS NOT NULL AND hd IS NOT NULL AND NOT coalesce(hf_plausible,false) THEN 'hf_nonstandard_disagreement'
    WHEN rq_status='rq_supported' AND original_status='source_open_conflict' THEN 'source_disagreement'
    WHEN rq_status='rq_supported' AND old_known AND hf_plausible THEN 'two_bounds_same_open'
    WHEN rq_status='rq_supported' THEN 'rq_bounds_same_open'
    WHEN old_known AND NOT coalesce(hf_plausible,false) THEN 'legacy_nonstandard_band'
    WHEN old_known AND rq_status='rq_bounds_absent' THEN 'one_source_missing_band'
    WHEN old_known AND rq_status IN ('open_disagreement','reference_disagreement','rq_outside_band','rq_nonstandard_band','rq_off_tick') THEN 'source_disagreement'
    WHEN old_known THEN 'hf_bounds_same_open'
    ELSE rq_status
  END AS status
  FROM quality
)
SELECT date,code,raw_open,
 CASE WHEN status IN ('two_bounds_same_open','rq_bounds_same_open') THEN ru/100.
      WHEN status='hf_bounds_same_open' THEN hu/100. END AS high_limit,
 CASE WHEN status IN ('two_bounds_same_open','rq_bounds_same_open') THEN rd/100.
      WHEN status='hf_bounds_same_open' THEN hd/100. END AS low_limit,
 status IN ('two_bounds_same_open','rq_bounds_same_open','hf_bounds_same_open') AS verified,
 status,rq_status,original_status,out_date,
 rq_open,rq_ref,rq_up,rq_down,hf_up,hf_down
FROM verdict
