
# CodeScope – Semantic Code Search Engine

CodeScope is an AI-powered semantic code search application that helps developers find relevant Python functions using natural language queries instead of manually searching through large codebases.

It uses Sentence Transformers and cosine similarity to understand the meaning of a search query and retrieve the most relevant code snippets.

**Live Demo:** https://semantic-code-search-engine-nrajvt9yq6qnuubkwugmyp.streamlit.app/

**GitHub Repository:** https://github.com/sandhyaaperala/semantic-code-search-engine

---

## Features

- **Semantic Code Search:** Search Python functions using natural language queries.
- **Multiple Code Sources:** Search a sample codebase, upload a ZIP project, or index a public GitHub repository.
- **AST-Based Function Extraction:** Extract Python functions and source code using Python's Abstract Syntax Tree.
- **Text Embeddings:** Generate semantic embeddings using Sentence Transformers.
- **Similarity Ranking:** Calculate cosine similarity to identify relevant functions.
- **Top-3 Results:** Display the three most relevant code matches.
- **Source Code Preview:** Expand results to view the corresponding function code.
- **File Filtering:** Filter search results by filename.
- **Search History:** Review previous search queries.
- **Project Statistics:** View information about the indexed codebase.

---

## Screenshots

### 1. CodeScope Homepage

![CodeScope Homepage](images/homepage.png)

### 2. Sample Codebase

![Sample Codebase](images/codebase.png)

### 3. ZIP Project Upload

![ZIP Project Upload](images/uploadfile.png)

### 4. GitHub Repository Indexing

![GitHub Repository Indexing](images/gitrepo.png)

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Web interface |
| Sentence Transformers | Semantic embeddings |
| all-MiniLM-L6-v2 | Pre-trained embedding model |
| Scikit-learn | Cosine similarity calculation |
| NumPy | Numerical operations |
| Python AST | Function extraction |
| GitHub API | Public repository indexing |

---

## How It Works

1. **Code Source Selection:** Select a sample codebase, upload a ZIP file, or provide a public GitHub repository URL.
2. **Function Extraction:** Parse Python files and extract functions using AST.
3. **Embedding Generation:** Convert extracted code and function information into numerical vector representations.
4. **Query Processing:** Convert the natural language search query into an embedding using the same model.
5. **Similarity Calculation:** Compare the query embedding with indexed function embeddings using cosine similarity.
6. **Result Ranking:** Rank the functions based on similarity and display the top three matches.

---

## Example Search Queries

Users can search for code using queries such as:

- Verify user credentials
- Create a database connection
- Handle authentication errors
- Process user input
- Convert response content into JSON

---

## Project Structure

```text
semantic-code-search-engine/
│
├── app.py
├── chunker.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── images/
│   ├── homepage.png
│   ├── codebase.png
│   ├── uploadfile.png
│   ├── gitrepo.png
│   ├── home.png
│   ├── auth-search.png
│   └── database-search.png
│
└── .streamlit/
    └── config.toml
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sandhyaaperala/semantic-code-search-engine.git
```

### 2. Navigate to the Project Directory

```bash
cd semantic-code-search-engine
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

*Note: The Sentence Transformer model may download automatically during its first execution.*

---

## Future Improvements

- Support for additional programming languages.
- Improved semantic ranking and retrieval.
- Performance optimization for larger codebases.
- Additional code analysis capabilities.

---

## Author

Developed as a project exploring semantic search, natural language processing, embeddings, and AI-powered developer tools.

**GitHub:** [sandhyaaperala](https://github.com/sandhyaaperala)

**Project Repository:** [Semantic Code Search Engine](https://github.com/sandhyaaperala/semantic-code-search-engine)

**Live Application:** [CodeScope](https://semantic-code-search-engine-nrajvt9yq6qnuubkwugmyp.streamlit.app/)
