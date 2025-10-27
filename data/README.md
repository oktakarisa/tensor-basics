# Data Folder - Required Downloads

This folder should contain the datasets needed for the assignment.

## Required Files

### 1. Iris.csv
**Status:** ⚠️ **DOWNLOAD REQUIRED**

**Source:** Kaggle - Iris Species Dataset  
**URL:** https://www.kaggle.com/datasets/uciml/iris

**Alternative URL:** UCI ML Repository  
https://archive.ics.uci.edu/ml/datasets/iris

**Instructions:**
1. Go to the Kaggle link above
2. Download `Iris.csv`
3. Place it in this `data/` folder
4. Ensure the file is named exactly: `Iris.csv`

**File Size:** ~5 KB  
**Records:** 150 samples  
**Columns:** Id, SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm, Species

---

### 2. train.csv (House Prices)
**Status:** ⚠️ **DOWNLOAD REQUIRED**

**Source:** Kaggle - House Prices: Advanced Regression Techniques  
**URL:** https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data

**Instructions:**
1. Go to the Kaggle competition link above
2. Download `train.csv` from the Data section
3. Place it in this `data/` folder
4. Ensure the file is named exactly: `train.csv`

**File Size:** ~460 KB  
**Records:** 1,460 samples  
**Columns:** 81 columns including SalePrice (target), GrLivArea, YearBuilt, etc.

**Note:** You may need to sign up for Kaggle and accept the competition rules to download.

---

### 3. MNIST Dataset
**Status:** ✅ **AUTO-DOWNLOADED**

**Source:** Automatically downloaded by TensorFlow/Keras  
**Instructions:** No manual download required!

When you run the MNIST model, TensorFlow will automatically:
1. Check if MNIST is cached on your system
2. Download it if not present (~11 MB)
3. Cache it for future use

**Location after download:** 
- Windows: `C:\Users\<username>\.keras\datasets\`
- Linux/Mac: `~/.keras/datasets/`

---

## Quick Download Checklist

- [ ] Downloaded `Iris.csv` from Kaggle
- [ ] Placed `Iris.csv` in `data/` folder
- [ ] Downloaded `train.csv` from Kaggle House Prices competition
- [ ] Placed `train.csv` in `data/` folder
- [ ] MNIST will auto-download when running the script

---

## Verification

After downloading, your `data/` folder should contain:

```
data/
├── Iris.csv           # ~5 KB
├── train.csv          # ~460 KB
└── README.md          # This file
```

You can verify by running:
```bash
# On Windows PowerShell
Get-ChildItem data\

# On Linux/Mac
ls -lh data/
```

---

## Troubleshooting

### Cannot download from Kaggle?
- You need a (free) Kaggle account
- For competitions, you must accept the rules
- Try downloading from alternative sources:
  - Iris: UCI ML Repository
  - House Prices: Ask instructor for data

### Files not loading in Python?
- Check file names are exact (case-sensitive)
- Ensure files are in `data/` folder
- Check file encoding (should be UTF-8)
- Verify files are not corrupted (can open in Excel/text editor)

### MNIST not downloading automatically?
- Check internet connection
- May need to configure proxy if behind firewall
- Alternative: Manually download from http://yann.lecun.com/exdb/mnist/

---

## Data Preview

### Iris.csv (first few rows)
```
Id,SepalLengthCm,SepalWidthCm,PetalLengthCm,PetalWidthCm,Species
1,5.1,3.5,1.4,0.2,Iris-setosa
2,4.9,3.0,1.4,0.2,Iris-setosa
3,4.7,3.2,1.3,0.2,Iris-setosa
...
```

### train.csv (House Prices - selected columns)
```
Id,MSSubClass,LotArea,OverallQual,YearBuilt,GrLivArea,SalePrice
1,60,8450,7,2003,1710,208500
2,20,9600,6,1976,1262,181500
3,60,11250,7,2001,1786,223500
...
```

---

Once you have downloaded both datasets, you're ready to run:

```bash
python main.py
```

or

```bash
jupyter notebook tensor_flow.ipynb
```

