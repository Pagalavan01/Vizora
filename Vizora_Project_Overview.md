# Vizora

## AI-Powered Scientific Research and Data Analysis Toolkit

**Vizora** is a reusable, provider-independent Python library designed
to assist researchers with descriptive data analysis, scientific
visualization, statistical interpretation, and research-oriented
reporting.

It integrates Large Language Models (LLMs) into existing Python research
workflows, allowing users to request charts and analytical explanations
using natural-language instructions from Jupyter Notebook or other
Python environments.

### Core philosophy

> **Python calculates. LLMs interpret and generate. Researchers
> validate.**

Python libraries perform data processing and statistical calculations.
The selected LLM helps understand user requests, generate visualization
code, and explain computed results. Researchers remain responsible for
reviewing and validating analytical conclusions.

------------------------------------------------------------------------

## 1. Project goals

Vizora aims to:

-   Generate charts from natural-language instructions.
-   Interpret descriptive statistics and dataset patterns.
-   Identify potentially meaningful trends, anomalies, and
    relationships.
-   Explain existing visualizations.
-   Produce research-oriented descriptions and structured reports.
-   Support multiple LLM providers without tying the library to one
    vendor.
-   Work as a reusable Python package across notebooks and other Python
    applications.

Vizora is intended for students, researchers, data analysts, and other
users working with structured datasets.

------------------------------------------------------------------------

## 2. Main capabilities

### 2.1 Natural-language chart generation

Users describe the visualization they need. Vizora uses an LLM to
translate the request into Python plotting code and renders the
resulting chart in the user's environment.

Example:

``` python
ai.ai_chart("Generate a correlation heatmap for all numerical variables")
```

Potential visualizations include:

-   Histograms and density plots
-   Boxplots and violin plots
-   Correlation heatmaps
-   Scatter plots and regression plots
-   Bar charts and count plots
-   Time-series and monthly trend charts
-   Pair plots
-   Other appropriate statistical visualizations

Charts should support publication-oriented formatting, including
readable labels, titles, legends, resolution, and export options.

### 2.2 Dataset interpretation

Vizora calculates descriptive statistics locally and provides the
relevant summaries to the selected LLM for interpretation.

Example:

``` python
ai.ai_interpret(
    focus="AQI distribution and pollutant relationships"
)
```

Interpretations may include:

1.  Dataset overview
2.  Key statistical observations
3.  Variable distributions
4.  Relationships between variables
5.  Potential anomalies
6.  Possible research implications
7.  Limitations and cautions

The LLM must not invent statistical values. Numerical results should
come from Python calculations.

### 2.3 Dataset insights

Vizora can help identify patterns or questions worth investigating.

``` python
ai.ai_insights(
    objective="Identify important patterns associated with AQI"
)
```

Insights should be grounded in supplied statistics and clearly
distinguish observations from hypotheses.

### 2.4 Chart explanation

Vizora can produce a research-oriented explanation of an existing chart
or a chart description.

``` python
ai.ai_chart_explain(
    chart="PM2.5 vs AQI scatter plot"
)
```

Where possible, chart explanations should use the underlying data and
calculated statistics rather than relying only on a chart title.

### 2.5 Future report generation

A future reporting feature may combine dataset summaries, selected
charts, interpretations, and limitations into a structured
descriptive-analysis report.

------------------------------------------------------------------------

## 3. Provider-independent LLM integration

Vizora will not be limited to Google Gemini. It will use a provider
abstraction layer so that its core analytical features can work with
different LLM services.

Potential integrations include:

-   Google Gemini
-   OpenAI
-   Anthropic Claude
-   Groq-hosted models
-   Ollama and compatible local models
-   Other services that expose supported API interfaces

An OpenAI-compatible adapter may support additional services that
implement compatible request and response formats. Compatibility must be
verified per provider; authentication, tool calling, structured outputs,
rate limits, and other capabilities can differ.

### Provider configuration example

``` python
from vizora import Vizora

ai = Vizora(
    provider="google",
    model="provider-supported-model-id"
)
```

Switching providers should not require changes to chart-generation or
interpretation calls:

``` python
ai.ai_chart("Generate a correlation heatmap")
```

Provider names, model identifiers, and optional capabilities should be
validated against the provider integration. Model identifiers must be
configurable rather than hardcoded as permanent assumptions.

------------------------------------------------------------------------

## 4. API key configuration

Each Vizora user supplies their own API key. Vizora does not
distribute, share, or embed the developer's personal API credentials.

Two primary configuration methods will be supported.

### Method A: `.env` file (recommended for most users)

The user creates a `.env` file in their own project directory, for
example:

``` text
MyResearch/
├── .env
├── research.ipynb
└── data.csv
```

Example `.env`:

``` env
VIZORA_PROVIDER=google
VIZORA_MODEL=provider-supported-model-id
GEMINI_API_KEY=the_users_own_key
```

Users only need to configure the provider they intend to use. Other
provider keys can be omitted.

The notebook can then initialize Vizora from the environment:

``` python
from vizora import Vizora

ai = Vizora.from_env()
ai.load_data(df)
```

Vizora reads the configuration and obtains the relevant provider
credential without requiring the user to paste the key into notebook
cells.

### Method B: Direct Python configuration

Users may provide a key when constructing the Vizora instance:

``` python
from vizora import Vizora

ai = Vizora(
    provider="google",
    model="provider-supported-model-id",
    api_key="the_users_own_key"
)
```

This method is convenient for temporary or programmatic use. However,
hardcoding credentials in notebooks is discouraged because notebooks may
be shared, committed to source control, or exported.

### Environment-variable support

Advanced users and managed environments may configure provider
credentials directly as operating-system environment variables.

Example:

``` text
GEMINI_API_KEY
OPENAI_API_KEY
ANTHROPIC_API_KEY
GROQ_API_KEY
```

### Credential security requirements

-   Never include a developer's API key in the published package.
-   Never commit `.env` files to Git.
-   Include `.env` and other secret files in `.gitignore`.
-   Provide a `.env.example` containing placeholder values only.
-   Never print API keys in logs, tracebacks, or diagnostics.
-   Do not silently transmit dataset contents when a dataset is loaded.
-   Explain that `.env` files are plain text and must be protected.
-   Prefer environment variables or a secret manager in shared and
    production environments.

------------------------------------------------------------------------

## 5. Dataset handling and privacy

Vizora should accept Pandas DataFrames and build a structured
understanding of the dataset.

The dataset intelligence layer may calculate and organize:

-   Dataset dimensions
-   Column names and data types
-   Missing-value counts and percentages
-   Duplicate counts
-   Descriptive statistics
-   Categorical summaries
-   Date ranges and time-related metadata
-   Representative sample rows, when appropriate

The default design should avoid sending the entire dataset to an LLM.
Instead, Vizora should send the minimum context needed for the task,
such as column metadata, computed summaries, and carefully selected
sample information.

Users should be informed about what information is sent to the selected
provider. Sensitive, confidential, or personally identifiable data
should not be sent without appropriate authorization and safeguards.

Loading a dataset must not itself trigger an LLM request. API calls
happen only when the user explicitly invokes an AI-powered function.

------------------------------------------------------------------------

## 6. Division of responsibilities

Vizora will keep deterministic data analysis separate from
LLM-generated interpretation.

### Python responsibilities

Python libraries should perform:

-   Data loading and validation
-   Missing-value and duplicate analysis
-   Descriptive statistics
-   Correlation calculations
-   Outlier calculations
-   Statistical tests
-   Data transformations
-   Plot rendering and file export

Potential libraries include:

-   Pandas
-   NumPy
-   SciPy
-   Statsmodels
-   Matplotlib
-   Seaborn
-   Plotly

### LLM responsibilities

The selected LLM may:

-   Interpret a user's natural-language request
-   Recommend an appropriate visualization
-   Generate plotting code or a validated chart specification
-   Explain computed statistical results
-   Summarize patterns and limitations
-   Draft research-oriented descriptions

LLMs must not be treated as the source of truth for numerical
calculations. Interpretations should distinguish correlation from
causation and must not claim statistical significance unless a suitable
statistical test has actually been performed.

------------------------------------------------------------------------

## 7. Safe chart-code execution

LLM-generated code is untrusted input. Vizora must not blindly execute
arbitrary generated Python.

The chart-generation workflow should:

1.  Receive the user's chart request.
2.  Provide the LLM with relevant dataset metadata and constraints.
3.  Generate code or, preferably where practical, a constrained chart
    specification.
4.  Validate the generated output.
5.  Display generated code or the proposed chart specification for
    review.
6.  Execute only through a controlled mechanism.
7.  Render the chart in the user's environment.

The execution layer should restrict access to files, operating-system
commands, network operations, imports, and other capabilities that are
unnecessary for plotting. A simple `exec()` call is not a security
boundary. The implementation should use a carefully constrained plotting
API or an appropriately isolated execution environment.

Researchers should be able to inspect and validate generated
visualizations before using them in publications.

------------------------------------------------------------------------

## 8. Proposed public API

The following illustrates the intended user experience. Exact signatures
may be refined during implementation.

``` python
import pandas as pd
from vizora import Vizora

df = pd.read_csv("research_dataset.csv")

ai = Vizora.from_env()
ai.load_data(df)

# Generate a chart
ai.ai_chart("Generate a correlation heatmap")

# Interpret the dataset
ai.ai_interpret(
    focus="Distribution and relationships among the variables"
)

# Discover insights
ai.ai_insights(
    objective="Identify meaningful patterns in the dataset"
)

# Explain a chart
ai.ai_chart_explain(
    chart="Monthly trend of the target variable"
)
```

The library should also support explicit provider configuration using a
user's own API key.

------------------------------------------------------------------------

## 9. Proposed package architecture

Vizora will use a standard Python package layout suitable for
installation and distribution.

``` text
Vizora/
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
│
├── src/
│   └── vizora/
│       ├── __init__.py
│       ├── config.py
│       ├── client.py
│       ├── dataset.py
│       ├── charts.py
│       ├── interpretation.py
│       ├── insights.py
│       ├── statistics.py
│       ├── execution.py
│       ├── report.py
│       │
│       └── providers/
│           ├── __init__.py
│           ├── base.py
│           ├── google.py
│           ├── openai.py
│           ├── anthropic.py
│           ├── groq.py
│           ├── ollama.py
│           └── openai_compatible.py
│
├── tests/
├── examples/
└── docs/
```

This is a proposed structure; modules and provider adapters should be
added as the corresponding features are implemented.

### Important packaging principles

-   Use `pyproject.toml` for modern Python packaging metadata and build
    configuration.
-   Keep the package independent of Antigravity and Jupyter.
-   Make notebook display support a convenience, not a core requirement.
-   Return usable Python objects and figures where appropriate.
-   Keep provider integrations modular.
-   Use optional dependencies for provider SDKs and optional
    visualization features.
-   Include automated tests, examples, and user documentation.

------------------------------------------------------------------------

## 10. Development and distribution workflow

### Development environment

**Antigravity** will be used to develop, edit, test, and maintain the
Vizora source code.

### Usage and testing environment

**Jupyter Notebook / Anaconda** will be used to test Vizora with real
research datasets and demonstrate its capabilities.

Vizora should also work in:

-   Google Colab
-   VS Code
-   Standard Python scripts
-   Other compatible Python environments

### Distribution strategy

1.  Develop the package in a GitHub repository.
2.  Add documentation, examples, tests, and a suitable open-source
    license.
3.  Validate package installation and behavior in a clean Python
    environment.
4.  Publish a release to PyPI so users can install it with `pip`.
5.  Consider conda-forge distribution later if it is useful to the
    project and its users.

The eventual PyPI installation command is intended to be:

``` bash
pip install vizora
```

This command will work once the package name is available and the first
release has been published. Until then, users can install from a Git
repository or a local development checkout.

------------------------------------------------------------------------

## 11. Implementation roadmap

Development will proceed in phases. Each phase should be tested before
the next begins.

### Phase 1 --- Project setup and LLM integration

-   Create the package repository and directory structure.
-   Configure Python packaging.
-   Set up `.env`, `.env.example`, and `.gitignore`.
-   Implement provider configuration and a common provider interface.
-   Integrate the first provider.
-   Add connection validation and clear error handling.
-   Verify authentication without exposing credentials.

**Deliverable:** A working, secure connection to at least one LLM
provider through the Vizora interface.

### Phase 2 --- Dataset intelligence

-   Implement `load_data()`.
-   Extract column names and data types.
-   Calculate dataset dimensions, missing values, and duplicates.
-   Generate descriptive and categorical summaries.
-   Format metadata for LLM requests.
-   Establish privacy-conscious context selection.

**Deliverable:** Vizora can understand a Pandas DataFrame and prepare
useful analytical context.

### Phase 3 --- AI chart generation

-   Implement `ai_chart()`.
-   Design chart-generation prompts or structured specifications.
-   Generate and validate plotting instructions.
-   Display generated code or specifications for review.
-   Implement controlled execution.
-   Render charts in notebooks and other supported environments.
-   Add PNG, SVG, and PDF export.

**Deliverable:** Natural-language chart generation with review and
execution safeguards.

### Phase 4 --- Dataset interpretation

-   Implement `ai_interpret()`.
-   Calculate statistics locally using Python.
-   Send relevant summaries to the selected LLM.
-   Generate structured, evidence-grounded interpretations.
-   Include limitations and appropriate cautions.

**Deliverable:** Research-oriented dataset interpretations based on
actual calculated results.

### Phase 5 --- Advanced analytical features

-   Implement `ai_insights()`.
-   Implement `ai_chart_explain()`.
-   Add correlation and outlier interpretation.
-   Develop structured descriptive-analysis reports.

**Deliverable:** A broader set of reusable research-assistance
functions.

### Phase 6 --- Provider expansion and optimization

-   Add additional provider adapters.
-   Support compatible custom API endpoints where practical.
-   Handle provider-specific model capabilities.
-   Add usage tracking, rate-limit handling, retries, and useful errors.
-   Consider caching reusable metadata and results where appropriate.

**Deliverable:** Reliable multi-provider LLM support.

### Phase 7 --- Testing, documentation, and release

-   Test with different research datasets.
-   Test numerical, categorical, date-based, and incomplete data.
-   Add automated tests and examples.
-   Validate installation in clean environments.
-   Complete README and user documentation.
-   Prepare the first GitHub and PyPI release.

**Deliverable:** A documented, reusable Python library ready for public
use.

------------------------------------------------------------------------

## 12. Quality and reliability principles

Vizora should follow these principles throughout development:

1.  **Provider independence:** Core analytical functions should not
    depend on one LLM vendor.
2.  **Local computation first:** Deterministic statistics and chart
    rendering should happen in Python.
3.  **Explicit AI calls:** Loading data must not trigger automatic LLM
    requests.
4.  **Credential safety:** Users supply and protect their own API keys.
5.  **Data minimization:** Send only the information needed for a
    specific request.
6.  **Controlled execution:** Treat LLM-generated code as untrusted.
7.  **Reproducibility:** Preserve chart parameters, code or
    specifications, and relevant analysis context where practical.
8.  **Research integrity:** Clearly communicate uncertainty,
    limitations, and the difference between association and causation.
9.  **Environment independence:** Vizora should not require Antigravity
    or Jupyter to operate.
10. **Clear documentation:** Users should be able to install, configure,
    and use Vizora without needing to understand its internal
    implementation.

------------------------------------------------------------------------

## Project identity

**Name:** Vizora\
**Description:** AI-powered scientific research and data analysis
toolkit\
**Type:** Reusable, provider-independent Python library\
**Primary interface:** Python API\
**Primary research environment:** Jupyter Notebook / Anaconda\
**Development environment:** Antigravity\
**Initial distribution target:** GitHub, followed by PyPI\
**LLM configuration:** User-provided API keys through `.env`,
environment variables, or explicit Python configuration

### Guiding principle

> **Python calculates. LLMs interpret and generate. Researchers
> validate.**

Vizora aims to make scientific data exploration and descriptive
analysis more accessible and efficient while keeping researchers in
control of their data, code, and conclusions.
