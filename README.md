# Predicting Future Large Firms with Machine Learning

- **Author:** Niruban Jeyarajah
- **Class:** Advanced Data Analysis
- **University:** HEC LAUSANNE
- **Semester:** Autumn 2026

This project tests whether financial and stock-market data can predict which US small or medium-sized firm can become large within the next five years.

- **Report:** `report/Niruban_Report_ADA_2026.pdf`
- **Video:** https://drive.google.com/file/d/11TY5Nx9GJkqP7G66NZB94yJK-H5rRTw6/view?usp=sharing


## Structure

| File | Content |
|---|---|
| `notebooks/01_data_preparation.ipynb` | Cleaning, merging, construction of Y |
| `notebooks/02_data_checks.ipynb` | Checks and descriptive statistics |
| `notebooks/03_models.ipynb` | Models and results (top 10%) |
| `notebooks/04_robustness.ipynb` | Robustness check (top 20%) |
| `notebooks/ml_functions.py` | Functions used by notebooks 03 and 04 |

## Data

The data used are from CRSP and Compustat which comes from WRDS. It is licensed and can't be redistributed, so it is not in this repository. Download these three files as CSV and put them in a folder called `Data/`, next to notebooks/.

**`data_financials.csv`: Compustat Fundamentals Annual**
- Period: January 1999 to December 2025
- Filters: INDFMT = INDL, DATAFMT = STD, CONSOL = C, currency = USD, company status = active and inactive firms
- Columns: costat, curcd, datafmt, indfmt, consol, gvkey, datadate, conm, cusip,
  fyr, sic, fyear, at, ceq, che, dlc, dltt, lt, ni, sale, xrd, capx, oancf, csho, teq

**`data_stocks.csv`: CRSP Monthly Stock File (CIZ format)**
- Period: January 2000 to December 2025
- Filters: SecurityType = EQTY, SecuritySubType = COM, USIncFlg = Y,PrimaryExch = N, A or Q
- Columns: PERMNO, HdrCUSIP, PrimaryExch, USIncFlg, IssuerType, SecurityType,
  SecuritySubType, ShareType, DelActionType, DelReasonType, Ticker, PERMCO, SICCD,
  ICBIndustry, IssuerNm, MthCalDt, MthPrc, MthDelFlg, MthCap, MthRet, ShrOut

**`merge.csv`: CRSP/Compustat Merged linking table**
- Filters: LINKTYPE = LC, LU (LINKPRIM = P, C is applied in notebook 01)
- Columns: gvkey, LINKPRIM, LIID, LINKTYPE, LPERMNO, LPERMCO, LINKDT, LINKENDDT


## How to run

Python 3.13.9. Install the packages:

```
pip install -r requirements.txt
```

Then run the notebooks from top to bottom, in this order:
1. `01_data_preparation.ipynb` with `TOP = 0.8` (creates the top 20% dataset)
2. `01_data_preparation.ipynb` with `TOP = 0.9` (creates the main dataset)
3. `02_data_checks.ipynb`
4. `03_models.ipynb`
5. `04_robustness.ipynb`

## Time

To run all the notebooks require around 10 minutes on a laptop.

## Tools

The use of generative AI is declared in the appendix of the report.
