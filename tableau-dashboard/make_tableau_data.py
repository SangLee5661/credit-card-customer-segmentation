"""DACON 신용카드 세그먼트 원본(parquet) → Tableau용 집계 CSV

결과: tableau-dashboard/data/세그먼트_집계.csv  (UTF-8 BOM)
집계 단위: 기준년월 × 등급 × 연령대 × 성별 × 거주시도 × 생애단계
- 고객 단위 데이터는 내보내지 않음 (태블로 퍼블릭 공개 대비)
- 비율 지표는 Tableau에서 SUM(분자)/SUM(분모)로 계산하도록 합계만 저장

실행:
    DACON_TRAIN_DIR=<압축 해제한 train 폴더> python make_tableau_data.py
"""
import os
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
RAW = Path(os.getenv("DACON_TRAIN_DIR", HERE / "data" / "train")).as_posix()
OUT = HERE / "data" / "세그먼트_집계.csv"

con = duckdb.connect()
for alias, folder in [("m", "1.회원정보"), ("cr", "2.신용정보"), ("s", "3.승인매출정보"), ("p", "8.성과정보")]:
    con.sql(f"CREATE VIEW {alias} AS SELECT * FROM read_parquet('{RAW}/{folder}/*.parquet')")

SQL = """
WITH base AS (
    SELECT
        m.기준년월,
        m.Segment                                   AS 등급,
        m.연령                                      AS 연령대,
        CASE m.남녀구분코드 WHEN 1 THEN '남성' WHEN 2 THEN '여성' END AS 성별,
        m.거주시도명                                AS 거주시도,
        m.Life_Stage                                AS 생애단계,
        s.이용금액_일시불_B0M + s.이용금액_할부_B0M AS 신판금액,
        s.이용금액_CA_B0M                           AS CA금액,
        cr.카드이용한도금액                         AS 한도,
        p.잔액_신판평균한도소진율_r3m               AS 소진율,
        s.쇼핑_도소매_이용금액 + s.쇼핑_백화점_이용금액 + s.쇼핑_마트_이용금액
          + s.쇼핑_슈퍼마켓_이용금액 + s.쇼핑_편의점_이용금액 + s.쇼핑_아울렛_이용금액
          + s.쇼핑_온라인_이용금액 + s.쇼핑_기타_이용금액                       AS 쇼핑,
        s.교통_주유이용금액 + s.교통_정비이용금액 + s.교통_통행료이용금액
          + s.교통_버스지하철이용금액 + s.교통_택시이용금액 + s.교통_철도버스이용금액 AS 교통,
        s.여유_운동이용금액 + s.여유_Pet이용금액 + s.여유_공연이용금액 + s.여유_공원이용금액
          + s.여유_숙박이용금액 + s.여유_여행이용금액 + s.여유_항공이용금액 + s.여유_기타이용금액 AS 여유,
        s.납부_통신비이용금액 + s.납부_관리비이용금액 + s.납부_렌탈료이용금액
          + s.납부_가스전기료이용금액 + s.납부_보험료이용금액 + s.납부_유선방송이용금액
          + s.납부_건강연금이용금액 + s.납부_기타이용금액                       AS 납부
    FROM m
    JOIN s  USING (ID, 기준년월)
    JOIN cr USING (ID, 기준년월)
    JOIN p  USING (ID, 기준년월)
)
SELECT
    기준년월,
    strftime(strptime(CAST(기준년월 AS VARCHAR), '%Y%m'), '%Y-%m-01') AS 기준일,
    등급, 연령대, 성별, 거주시도, 생애단계,
    COUNT(*)                                        AS 고객수,
    SUM(신판금액)                                   AS 신판금액_합계,
    SUM(CA금액)                                     AS CA금액_합계,
    SUM(한도)                                       AS 한도_합계,
    SUM(소진율)                                     AS 소진율_합계,
    SUM(CASE WHEN 신판금액 = 0 THEN 1 ELSE 0 END)   AS 무이용_고객수,
    SUM(쇼핑) AS 쇼핑_합계, SUM(교통) AS 교통_합계, SUM(여유) AS 여유_합계, SUM(납부) AS 납부_합계
FROM base
GROUP BY ALL
ORDER BY 기준년월, 등급, 연령대, 성별, 거주시도, 생애단계
"""

df = con.sql(SQL).df()
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print(f"저장: {OUT}  ({len(df):,}행)")
