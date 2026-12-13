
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
    page_title="Semantic Code Search Engine",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Semantic Code Search Engine")
st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .stButton > button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #1d4ed8;
        color: white;
    }

    div[data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
    }
    div[data-testid="stMetric"] {
    background-color: #e0e7ff;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #a5b4fc;
}

div[data-testid="stMetric"] label {
    color: #1e293b !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #1e3a8a !important;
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




search_mode = st.radio(
    "Choose search mode",
    ["Sample Codebase", "Upload Your Project", "GitHub Repository"],
    horizontal=True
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

            st.subheader("Project Indexing Summary")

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
    st.subheader("Search a GitHub Repository")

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

    st.subheader("GitHub Indexing Summary")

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

st.subheader("Codebase Statistics")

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
    "Enter your search query",
    placeholder="Example: verify login credentials",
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
    st.subheader("Search Results")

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
                st.markdown(f"### {i}. {fn['name']}")
                st.caption(f"File: {fn['file']}")

            with col2:
                st.metric("Similarity", f"{score:.2%}")

                if score >= 0.60:
                    st.success("Strong semantic match")
                elif score >= 0.40:
                    st.info("Moderate semantic match")
                else:
                    st.warning("Low semantic match")

            st.caption(f"Line: {fn.get('line', 'N/A')}")
            st.write(f"**Description:** {fn.get('doc', 'No description available')}")
            with st.expander("View Source Code"):
                st.code(fn["code"], language="python")
    if st.session_state["search_history"]:
        st.subheader("Recent Searches")

        for previous_query in reversed(st.session_state["search_history"]):
            st.write(f"🔎 {previous_query}")