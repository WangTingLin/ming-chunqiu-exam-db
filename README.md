# 明代科舉《春秋》義題目資料庫

Ming Dynasty Civil Examination *Spring and Autumn Annals* Question Database

[![DOI](https://zenodo.org/badge/1179644373.svg)](https://doi.org/10.5281/zenodo.22186744)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

## 簡介

本資料庫蒐羅明代科舉考試中《春秋》一經的義題，涵蓋會試與鄉試，共 **702 道試題**、**1,747 條搭股**，跨越 **121 個科年**，起自洪武四年（1371），迄於天啟七年（1627）。

所謂「搭股」，指一道《春秋》義題由《春秋》經文中數條不相連屬的記事拼合而成。本資料庫逐題著錄其構成之經文條目，並標注各條所屬公、年及原文，以供搭股形態的量化分析。

資料來源包括《天一閣藏明代科舉錄選刊・會試錄》、《明代登科錄彙編》、上海圖書館藏本、硃卷等。

## 線上使用

檢索介面已部署於 GitHub Pages，免安裝直接開啟：

| 網址 | 說明 |
|------|------|
| <https://wangtinglin.github.io/ming-chunqiu-exam-db/> | 檢索介面 |
| <https://wangtinglin.github.io/ming-chunqiu-exam-db/data.json> | 原始資料（可供程式直接讀取） |
| <https://doi.org/10.5281/zenodo.22186744> | Zenodo 長期典藏頁（引用用） |

## 收錄範圍

| 考試類別 | 題數 |
|---------|-----:|
| 會試 | 225 |
| 應天鄉試 | 245 |
| 順天鄉試 | 116 |
| 江西鄉試 | 116 |
| **合計** | **702** |

## 檔案結構

```
.
├── data.json           # 資料庫主體（JSON 陣列，702 筆）
├── index.html          # 檢索介面（唯讀，即線上公開版）
├── edit.html           # 編修介面（僅供維護者在本機使用，見下）
└── chunqiu-analysis/   # 搭股數量的統計分析（t 檢定、效果量、變點檢測）
```

### 關於 `edit.html`

`edit.html` 供資料維護者新增、修改、刪除題目，並可用 GitHub Token 將 `data.json` 同步回本倉庫。

由於它會處理存取憑證，**只能在本機開啟使用**：下載本倉庫後以瀏覽器開啟該檔即可。程式已內建來源檢查，透過 GitHub Pages 等公開網址開啟時，同步功能與 Token 輸入介面一律停用 —— 公開來源的 `localStorage` 並非存放憑證的安全位置。

需要建立 Token 時，請使用 [fine-grained token](https://github.com/settings/personal-access-tokens/new)，Repository access 只勾選本倉庫，權限只給 `Contents: Read and write`，並設定到期日。

## 資料格式

`data.json` 為一 JSON 陣列，每個元素代表一道試題：

| 欄位 | 型別 | 說明 |
|------|------|------|
| `id` | number | 流水號 |
| `examType` | string | 考試類別（會試／應天鄉試／順天鄉試／江西鄉試） |
| `session` | number | 科次 |
| `examYear` | string | 科年（年號紀年） |
| `questionSeq` | number | 該科中的題序 |
| `stockCount` | number | 搭股數 |
| `fullText` | string | 完整題目原文（各股以「／」分隔） |
| `source` | string | 文獻出處 |
| `stocks` | array | 各搭股的結構化著錄 |

`stocks` 陣列中每個元素：

| 欄位 | 型別 | 說明 |
|------|------|------|
| `seq` | number | 股序 |
| `code` | string | 經文編碼（公別代碼-年-條次） |
| `duke` | string | 所屬公（如「僖公」） |
| `year` | number | 該公在位年數 |
| `text` | string | 該股經文 |
| `abbrev` | string | 題目中的節略形式（若有） |

範例：

```json
{
  "id": 1,
  "examType": "會試",
  "session": 1,
  "examYear": "洪武四年",
  "questionSeq": 1,
  "stockCount": 6,
  "fullText": "公會晉侯齊侯宋公蔡侯鄭伯衛子莒子盟于踐土／陳侯如會／……",
  "source": "天一閣藏明代科舉錄選刊・會試錄",
  "stocks": [
    {
      "seq": 1,
      "code": "e-28-8",
      "duke": "僖公",
      "year": 28,
      "text": "公會晉侯齊侯宋公蔡侯鄭伯衛子莒子盟于踐土",
      "abbrev": ""
    }
  ]
}
```

## 使用方式

線上版見上方「線上使用」；也可下載本倉庫後直接以瀏覽器開啟 `index.html`。於程式中讀取 `data.json`：

```python
import json

with open("data.json", encoding="utf-8") as f:
    questions = json.load(f)

print(len(questions))                      # 702
print(sum(len(q["stocks"]) for q in questions))  # 1747
```

## 統計分析

`chunqiu-analysis/` 收錄搭股數量的統計分析程式碼與資料，以成化十四年（1478）為分界檢定搭股數量的變化，並以五種變點檢測演算法交叉驗證結構斷裂點。詳見該目錄下的 README。

## 引用

如使用本資料庫，請引用：

> 王亭林（2026）。《明代科舉〈春秋〉義題目資料庫》（版本 1.0.0）〔資料集〕。Zenodo。https://doi.org/10.5281/zenodo.22186744

本資料庫已於 Zenodo 長期典藏，具永久識別碼：

| DOI | 指向 | 使用時機 |
|-----|------|---------|
| [10.5281/zenodo.22186744](https://doi.org/10.5281/zenodo.22186744) | 所有版本（concept DOI） | 一般引用、徽章連結 |
| [10.5281/zenodo.22186745](https://doi.org/10.5281/zenodo.22186745) | v1.0.0（version DOI） | 論文中須標明所用之確切版本時 |

BibTeX：

```bibtex
@dataset{wang_2026_chunqiu_exam_db,
  author    = {王亭林},
  title     = {明代科舉《春秋》義題目資料庫},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.22186744},
  url       = {https://doi.org/10.5281/zenodo.22186744}
}
```

本倉庫附有 `CITATION.cff`，GitHub 頁面右側的「Cite this repository」可直接產生 BibTeX 與 APA 格式。

## 授權

- **資料與文件**：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — 可自由使用、修改、再散布，惟須標示出處。詳見 [LICENSE](LICENSE)。
- **程式碼**（`chunqiu-analysis/code/`、各 HTML 檢索介面）：[MIT](LICENSE-CODE)。

原始文獻本身為公有領域，本授權涵蓋的是本資料庫的著錄、編碼與結構化成果。
