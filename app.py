import ast
import json
import os
import zipfile
import tempfile
import requests
import base64

import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from chunker import extract_functions_from_source


st.set_page_config(
    page_title="CodeScope | Semantic Code Search",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<div class="codescope-header">
    <div class="brand">
        <div class="brand-icon">⌘</div>
        <div>
            <div class="brand-name">CodeScope</div>
            <div class="brand-tagline">SEMANTIC CODE INTELLIGENCE</div>
        </div>
    </div>
    <div class="header-status">
        <span class="status-dot"></span>
        Ready to search
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-section">
    <div class="hero-eyebrow">
        <span class="hero-line"></span>
        INTELLIGENT CODE DISCOVERY
    </div>
    <h1>
        Find code by <span class="hero-highlight">meaning.</span>
    </h1>
    <p>
        Explore your codebase with natural language.
        Find the right functions, understand their purpose,
        and navigate code faster.
    </p>
</div>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* =====================================================
   CODESCOPE — CLEAN, CONSISTENT INTERFACE
===================================================== */

:root {
    --cs-bg: #F6F5F0;
    --cs-surface: #FFFFFF;
    --cs-text: #344E41;
    --cs-muted: #778278;
    --cs-accent: #52796F;
    --cs-accent-light: #EAF1EB;
    --cs-border: #E1E8E0;
}

.stApp {
    background: var(--cs-bg);
    color: var(--cs-text);
    font-family: "Inter", sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 5.5rem !important;
    padding-bottom: 3rem !important;
}

/* Consistent section typography */
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
[data-testid="stHeading"] h1,
[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3 {
    color: var(--cs-text) !important;
    font-family: "Inter", sans-serif !important;
    font-weight: 650 !important;
    letter-spacing: -0.5px !important;
}

.stMarkdown h3,
[data-testid="stHeading"] h3 {
    font-size: 22px !important;
    line-height: 1.3 !important;
    margin: 1.1rem 0 0.65rem 0 !important;
}

.stMarkdown p {
    color: var(--cs-muted);
    font-size: 14px;
    line-height: 1.7;
}

label,
.stTextInput label,
.stSelectbox label {
    color: #40594B !important;
    font-weight: 600 !important;
}

/* Brand header */
.codescope-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    padding: 16px 22px;
    background: var(--cs-surface);
    border: 1px solid var(--cs-border);
    border-radius: 14px;
    margin-bottom: 42px;
    box-shadow: 0 2px 8px rgba(37, 41, 35, 0.025);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-icon {
    width: 42px;
    height: 42px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 11px;
    background: var(--cs-accent);
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 700;
}

.brand-name {
    color: #252923;
    font-size: 20px;
    font-weight: 750;
}

.brand-tagline {
    color: #858B82;
    font-size: 9px;
    letter-spacing: 1.5px;
    margin-top: 3px;
}

.header-status {
    color: var(--cs-accent);
    background: #EDF3EE;
    padding: 8px 13px;
    border-radius: 20px;
    font-size: 12px;
    white-space: nowrap;
}

.status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    background: var(--cs-accent);
    border-radius: 50%;
    margin-right: 6px;
}

/* Hero */
.hero-section {
    margin: 55px 0 42px;
}

.hero-eyebrow {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--cs-accent);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2.2px;
    margin-bottom: 20px;
}

.hero-line {
    width: 27px;
    height: 2px;
    background: var(--cs-accent);
    border-radius: 5px;
}

.hero-section h1 {
    color: var(--cs-text) !important;
    font-size: 52px !important;
    font-weight: 750 !important;
    letter-spacing: -2.5px !important;
    line-height: 1.12 !important;
    margin: 0 0 18px 0 !important;
}

.hero-highlight {
    color: #6B9080;
}

.hero-section p {
    color: #747D73;
    font-size: 16px;
    line-height: 1.8;
    max-width: 610px;
    margin-bottom: 0;
}

/* Text inputs */
.stTextInput input {
    min-height: 50px !important;
    padding: 0 16px !important;
    background: #FFFFFF !important;
    color: var(--cs-text) !important;
    border: 1px solid #DCE4DB !important;
    border-radius: 12px !important;
    font-size: 15px !important;
    box-shadow: 0 2px 6px rgba(37, 41, 35, 0.025);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.stTextInput input::placeholder {
    color: #929A90 !important;
    opacity: 1 !important;
}

.stTextInput input:focus {
    border-color: #6B9080 !important;
    box-shadow: 0 0 0 3px rgba(107, 144, 128, 0.13) !important;
    outline: none !important;
}

/* Select boxes */
.stSelectbox div[data-baseweb="select"] > div {
    background: #FFFFFF;
    border: 1px solid #D9DED6;
    border-radius: 10px;
}

/* Buttons */
.stButton button {
    min-height: 46px !important;
    padding: 0 24px !important;
    background: var(--cs-accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--cs-accent) !important;
    border-radius: 11px !important;
    font-size: 14px !important;
    font-weight: 650 !important;
    transition: background 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
}

.stButton button:hover {
    background: #416458 !important;
    border-color: #416458 !important;
    box-shadow: 0 4px 12px rgba(65, 100, 88, 0.18);
    transform: translateY(-1px);
}

.stButton button:active {
    transform: translateY(0);
}

/* Source selector */
div[data-testid="stRadio"] > label {
    color: var(--cs-text) !important;
    font-size: 14px !important;
    font-weight: 650 !important;
    margin-bottom: 12px !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}

div[data-testid="stRadio"] div[role="radiogroup"] label {
    background: #FFFFFF !important;
    border: 1px solid #E0E6DE !important;
    border-radius: 12px !important;
    padding: 11px 17px !important;
    cursor: pointer;
    transition: all 0.2s ease;
}

div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: #F0F4EF !important;
    border-color: #8AA99A !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: var(--cs-accent-light) !important;
    border: 1px solid var(--cs-accent) !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] label p {
    color: var(--cs-text) !important;
    font-weight: 600 !important;
}

/* Statistics metrics */
div[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid var(--cs-border) !important;
    border-radius: 14px !important;
    padding: 20px 22px !important;
    box-shadow: 0 3px 12px rgba(37, 41, 35, 0.035);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

div[data-testid="stMetric"]:hover {
    border-color: #A8BDAE !important;
    box-shadow: 0 6px 18px rgba(37, 41, 35, 0.06);
}

div[data-testid="stMetricLabel"] {
    color: #7B857A !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}

div[data-testid="stMetricValue"] {
    color: #41634D !important;
    font-size: 28px !important;
    font-weight: 700 !important;
}

/* Bordered search-result containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E3E9E2;
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 2px 10px rgba(37, 41, 35, 0.035);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #A8BDAE;
    box-shadow: 0 5px 16px rgba(37, 41, 35, 0.06);
}

/* Expanders and code display */
div[data-testid="stExpander"] {
    background: #FAFBF8;
    border: 1px solid #E3E8E0;
    border-radius: 10px;
    margin-top: 12px;
}

div[data-testid="stExpander"] summary {
    color: var(--cs-accent);
    font-weight: 600;
}

div[data-testid="stExpander"] summary:hover {
    color: #3F6258;
}

.stCodeBlock,
div[data-testid="stCodeBlock"] {
    background: #F0F4EF !important;
    border: 1px solid #DCE6DC !important;
    border-radius: 10px !important;
}

.stCodeBlock pre,
.stCodeBlock code {
    background: #F0F4EF !important;
    color: var(--cs-text) !important;
}

/* Captions, dividers and alerts */
.stCaption,
div[data-testid="stCaption"] {
    color: #858B82 !important;
}

hr {
    border-color: #E3E5DE;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Recent searches */
.recent-search-item {
    padding: 9px 12px;
    margin: 5px 0;
    background: #FFFFFF;
    border: 1px solid #E6EAE3;
    border-radius: 9px;
    color: #526457;
    font-size: 14px;
}

/* Responsive layout */
@media (max-width: 768px) {
    .block-container {
        padding: 1rem !important;
    }

    .codescope-header {
        padding: 12px;
        margin-bottom: 25px;
    }

    .brand-name {
        font-size: 17px;
    }

    .brand-tagline {
        font-size: 8px;
    }

    .header-status {
        padding: 7px 9px;
        font-size: 10px;
    }

    .hero-section {
        margin-top: 35px;
        margin-bottom: 30px;
    }

    .hero-section h1 {
        font-size: 36px !important;
        letter-spacing: -1.5px !important;
    }

    .hero-section p {
        font-size: 14px;
    }

    div[data-testid="stMetric"] {
        padding: 14px !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        padding: 10px !important;
    }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
### Find the code you need using natural language.

Search Python functions by describing what they do.
Upload your own Python project or explore the built-in sample codebase.

**Powered by:** Sentence Transformers · AST Parsing · Cosine Similarity
""")

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()



def create_index_from_zip(uploaded_zip):

    MAX_ZIP_SIZE = 20 * 1024 * 1024
    MAX_FILES = 500
    MAX_FILE_SIZE = 1 * 1024 * 1024
    MAX_TOTAL_SIZE = 50 * 1024 * 1024

    if uploaded_zip.size > MAX_ZIP_SIZE:
        raise ValueError("ZIP file must be smaller than 20 MB.")

    all_functions = []
    processed_files = 0

    with zipfile.ZipFile(uploaded_zip) as archive:

        files = [
            item for item in archive.infolist()
            if not item.is_dir()
        ]

        if len(files) > MAX_FILES:
            raise ValueError("ZIP contains too many files.")

        total_size = sum(item.file_size for item in files)

        if total_size > MAX_TOTAL_SIZE:
            raise ValueError("Uncompressed project is too large.")

        for item in files:

            if not item.filename.lower().endswith(".py"):
                continue

            if item.file_size > MAX_FILE_SIZE:
                continue

            try:
                source = archive.read(item).decode("utf-8")
                functions = extract_functions_from_source(source)

                processed_files += 1

                for fn in functions:

                    chunk = f"""
File: {item.filename}
Function Name: {fn['name']}
Docstring: {fn['doc']}
Code:
{fn['code']}
"""

                    embedding = model.encode(chunk)

                    all_functions.append({
                        "file": item.filename,
                        "name": fn["name"],
                        "doc": fn["doc"],
                        "line": fn["line"],
                        "code": fn["code"],
                        "embedding": embedding.tolist()
                    })

            except (UnicodeDecodeError, SyntaxError, ValueError):
                continue

    return all_functions, processed_files

def create_index_from_github(repo_url):

    from urllib.parse import urlparse, quote

    parsed = urlparse(repo_url.strip())

    if parsed.hostname != "github.com":
        raise ValueError("Please enter a valid GitHub repository URL.")

    parts = [part for part in parsed.path.strip("/").split("/") if part]

    if len(parts) < 2:
        raise ValueError("Enter a repository URL with owner and repository name.")

    owner = parts[0]
    repo = parts[1].removesuffix(".git")

    headers = {"User-Agent": "Semantic-Code-Search"}

    # Get repository information
    repo_api = f"https://api.github.com/repos/{owner}/{repo}"

    response = requests.get(
        repo_api,
        headers=headers,
        timeout=20
    )
    response.raise_for_status()

    repo_data = response.json()
    branch = repo_data["default_branch"]

    # Get repository file list
    tree_url = (
        f"https://api.github.com/repos/{owner}/{repo}"
        f"/git/trees/{quote(branch, safe='')}?recursive=1"
    )

    response = requests.get(
        tree_url,
        headers=headers,
        timeout=30
    )
    response.raise_for_status()
    tree_data = response.json()

    if tree_data.get("truncated"):
        raise ValueError(
            "This repository is too large to list completely. "
            "Please try a smaller repository."
        )

    files = tree_data.get("tree", [])

    python_files = [
        item for item in files
        if item.get("type") == "blob"
        and item["path"].lower().endswith(".py")
        and item.get("size", 0) <= 1 * 1024 * 1024
    ]

    if len(python_files) > 100:
        raise ValueError(
            "This repository contains more than 100 eligible Python files. "
            "Please try a smaller repository."
        )
    

    
    all_functions = []
    processed_files = 0

    for item in python_files:

        file_url = (
            f"https://api.github.com/repos/{owner}/{repo}"
            f"/contents/{quote(item['path'], safe='/')}"
        )

        try:
            file_response = requests.get(
                file_url,
                headers=headers,
                timeout=20
            )
            file_response.raise_for_status()

            file_data = file_response.json()

            if file_data.get("encoding") != "base64":
                continue

            source = base64.b64decode(
                file_data["content"]
            ).decode("utf-8")

            functions = extract_functions_from_source(source)
            processed_files += 1

            for fn in functions:

                chunk = f"""
File: {item['path']}
Function Name: {fn['name']}
Docstring: {fn['doc']}
Code:
{fn['code']}
"""

                embedding = model.encode(chunk)

                all_functions.append({
                    "file": item["path"],
                    "name": fn["name"],
                    "doc": fn["doc"],
                    "line": fn["line"],
                    "code": fn["code"],
                    "embedding": embedding.tolist()
                })

        except (
            requests.RequestException,
            UnicodeDecodeError,
            SyntaxError,
            ValueError
        ):
            continue

    return all_functions, processed_files




st.markdown("### Choose your code source")
st.caption("Select where you want to search for Python functions.")

search_mode = st.radio(
    "Search source",
    ["Sample Codebase", "Upload Your Project", "GitHub Repository"],
    horizontal=True,
    label_visibility="collapsed"
)


if search_mode == "Sample Codebase":

    with open("index.json", "r", encoding="utf-8") as f:
        all_functions = json.load(f)

elif search_mode == "Upload Your Project":

    uploaded_file = st.file_uploader(
        "Upload your Python project as a ZIP file",
        type=["zip"]
    )
    if uploaded_file is None:
        st.info("Please upload a ZIP file before indexing.")
        st.stop()

    if st.button("Index Uploaded Project"):

        try:
            with st.spinner("Extracting and indexing Python functions..."):
                indexed_functions, processed_files = create_index_from_zip(uploaded_file)

            st.session_state["processed_files"] = processed_files
            st.session_state["uploaded_index"] = indexed_functions
            st.session_state["uploaded_filename"] = uploaded_file.name

            st.success(
                f"Indexed {len(indexed_functions)} functions successfully!"
            )

            st.markdown("### Project Indexing Summary")

            col1, col2, col3= st.columns(3)

            with col1:
                st.metric("Python Files Processed", processed_files)

            with col2:
                st.metric("Functions Indexed", len(indexed_functions))

            with col3:
                st.metric(
                "Project Size",
                f"{uploaded_file.size / (1024 * 1024):.2f} MB"
                 )


        except zipfile.BadZipFile:
            st.error(
    "Invalid ZIP file. Please upload a valid, non-empty ZIP archive containing Python files.")
            st.stop()

        except ValueError as e:
            st.error(str(e))
            st.stop()
      
    if "uploaded_index" not in st.session_state:
        st.info("Click 'Index Uploaded Project' to prepare your codebase.")
        st.stop()

    all_functions = st.session_state["uploaded_index"]

    if st.session_state.get("uploaded_filename") != uploaded_file.name:
        st.warning("This is a different ZIP file. Click Index Uploaded Project.")
        st.stop()
else:
    st.markdown("### Search a GitHub Repository")

    repo_url = st.text_input(
        "Enter public GitHub repository URL",
        placeholder="https://github.com/username/repository"
    )

    if st.button("Index GitHub Repository"):

        if not repo_url.strip():
            st.warning("Please enter a GitHub repository URL.")

        else:
            try:
                with st.spinner("Fetching and indexing GitHub repository..."):

                    indexed_functions, processed_files = (
                        create_index_from_github(repo_url)
                    )

                st.session_state["github_index"] = indexed_functions
                st.session_state["github_filename"] = repo_url
                st.session_state["github_processed_files"] = processed_files

                st.success(
                    f"Indexed {len(indexed_functions)} functions successfully!"
                )

            except requests.HTTPError as e:
                st.error(f"GitHub request failed: {e}")

            except (requests.RequestException, ValueError) as e:
                st.error(f"Could not index repository: {e}")

    if "github_index" not in st.session_state:
        st.info("Enter a repository URL and click Index GitHub Repository.")
        st.stop()

    if st.session_state["github_filename"] != repo_url:
        st.warning("Repository URL changed. Please index it again.")
        st.stop()

    all_functions = st.session_state["github_index"]

    st.markdown("### GitHub Indexing Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Python Files Processed",
            st.session_state["github_processed_files"]
        )

    with col2:
        st.metric(
            "Functions Indexed",
            len(all_functions)
        )


if not all_functions:
    st.warning(
        "No Python functions were found. "
        "Please upload a ZIP containing valid Python files with functions."
    )
    st.stop()

st.markdown("### Codebase Statistics")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Functions", len(all_functions))

with col2:
    st.metric(
        "Python Files",
        len(set(fn["file"] for fn in all_functions))
    )
st.markdown("### Try these example queries")

st.write(
    "- Verify user credentials\n"
    "- Check email address validity\n"
    "- Connect to database\n"
    "- Process payment"
)
if "search_history" not in st.session_state:
    st.session_state["search_history"] = []
query = st.text_input(
    "Describe what you want to find",
    placeholder="e.g. verify user credentials, connect to a database...",
    key="search_query"
)

if st.button("Clear Search"):
    st.session_state["search_query"] = ""
    st.rerun()

if st.button("Search"):

    if not query.strip():
        st.warning("Please enter a search query.")
        st.stop()

    if query not in st.session_state["search_history"]:
        st.session_state["search_history"].append(query)

    query_embedding = model.encode([query])

    embeddings = [fn["embedding"] for fn in all_functions]

    scores = cosine_similarity(query_embedding, embeddings)[0]

    ranked_results = sorted(
        zip(all_functions, scores),
        key=lambda item: item[1],
        reverse=True
    )
    available_files = sorted(set(fn["file"] for fn in all_functions))

    selected_file = st.selectbox(
        "Filter results by file",
        ["All Files"] + available_files
    )
    if selected_file != "All Files":
        ranked_results = [
            (fn, score)
            for fn, score in ranked_results
            if fn["file"] == selected_file
        ]
    st.markdown("---")
    st.markdown("### Matching Functions")
    st.caption("Results ranked by semantic similarity to your query.")

    if not ranked_results:
        st.warning("No functions found in this codebase.")
        st.stop()

    st.write(f"Your query: **{query}**")
    st.caption(
        f"Showing {min(len(ranked_results), 3)} closest results."
    )

    for i, (fn, score) in enumerate(ranked_results[:3], start=1):

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(f"**{i:02d} · `{fn['name']}`**")
                st.caption(f"⌁ {fn['file']}")

            with col2:
                st.metric(
                    label="Relevance",
                    value=f"{score:.2%}",
                    help="Measures how closely the function's meaning matches your search query."
                    )

                if score >= 0.60:
                    st.markdown(
                        "<span style='background:#E4EFE6;color:#41634D;"
                        "padding:5px 10px;border-radius:20px;font-size:12px;'>"
                        "Strong match</span>",
                        unsafe_allow_html=True
                    )
                elif score >= 0.40:
                    st.markdown(
                        "<span style='background:#F0F0E5;color:#777348;"
                        "padding:5px 10px;border-radius:20px;font-size:12px;'>"
                        "Moderate match</span>",
                            unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        "<span style='background:#F4EAE5;color:#94634F;"
                        "padding:5px 10px;border-radius:20px;font-size:12px;'>"
                        "Low match</span>",
                        unsafe_allow_html=True
                     )
            st.caption(f"Line: {fn.get('line', 'N/A')}")
            st.markdown(
                f"<div style='color:#555D55; font-size:14px; line-height:1.7;'>"
                f"{fn.get('doc', 'No description available')}"
                f"</div>",
                unsafe_allow_html=True
                )
            with st.expander("View Source Code"):
                st.markdown(
    f"""
    <div style="
        background-color: #F0F4EF;
        border: 1px solid #DCE6DC;
        border-radius: 10px;
        padding: 16px;
        overflow-x: auto;
    ">
        <pre style="
            color: #344E41;
            font-family: Consolas, monospace;
            font-size: 13px;
            line-height: 1.7;
            white-space: pre;
            margin: 0;
        ">{__import__('html').escape(fn["code"])}</pre>
    </div>
    """,
    unsafe_allow_html=True
)
    if st.session_state["search_history"]:
        st.markdown("---")
        st.markdown("### Recent Searches")
        st.caption("Your latest search queries.")

        for previous_query in reversed(st.session_state["search_history"]):
            st.markdown(
                f"<div class='recent-search-item'>⌕ {__import__('html').escape(previous_query)}</div>",
                unsafe_allow_html=True
            )