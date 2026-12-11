"""Fixed monthly signal origins used in both development studies.

The caller supplies DuckDB view p. No origin or history crosses 2012-12-31.
"""


def build_decisions(db):
    db.execute("""CREATE TABLE decisions AS WITH calendar AS (SELECT date,
        row_number() OVER(ORDER BY date) idx,row_number() OVER(PARTITION BY year(date),month(date) ORDER BY date) dom
        FROM (SELECT DISTINCT date FROM p WHERE date BETWEEN DATE '2010-01-01' AND DATE '2012-12-31')), base AS (
          SELECT p.*,c.idx,c.dom,CASE WHEN p.is_suspended=false AND p.amount>0 AND p.close>0 AND p.preclose>0 THEN p.vendor_day_return END r
          FROM p JOIN calendar c USING(date)), f AS (
          SELECT date,code,price_segment,idx,dom,bound_status,count(r) OVER w n,idx-min(idx) OVER w span,
          1-exp(sum(ln(1+r)) OVER w) reversal,-stddev_samp(r) OVER w low_vol,
          avg(abs(r)/nullif(amount,0)) OVER w amihud FROM base
          WINDOW w AS (PARTITION BY code,price_segment ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW))
        SELECT * FROM f WHERE date>=DATE '2010-02-01' AND dom=1 AND n=20 AND span=19 AND bound_status='known'""")
