"""
setup.py — Package Installation Configuration
==============================================
TBML Hybrid ML Framework
"A Hybrid Machine Learning Framework for Detecting Trade-Based Money
 Laundering (TBML) in Cross-Border Finance: Bridging Compliance and Technology"

Target Journal: Expert Systems with Applications (Elsevier, Scopus Q1)
License: MIT
"""

from setuptools import setup, find_packages
import os

# Read long description from README
here = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(here, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

# Read requirements
with open(os.path.join(here, "requirements.txt"), encoding="utf-8") as f:
    requirements = [
        line.strip() for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="tbml-hybrid-ml-framework",
    version="1.0.0",
    author="[Author Name(s)]",
    author_email="[author@university.edu]",
    description=(
        "Hybrid Machine Learning Framework for Trade-Based Money Laundering "
        "Detection in Cross-Border Finance (Scopus Q1 Research Code)"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/[your-username]/tbml-hybrid-ml-framework",
    project_urls={
        "Paper":       "https://doi.org/10.XXXX/[DOI]",
        "Bug Reports": "https://github.com/[your-username]/tbml-hybrid-ml-framework/issues",
        "Source":      "https://github.com/[your-username]/tbml-hybrid-ml-framework",
    },
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "isort>=5.12.0",
        ],
        "gpu": [
            "tensorflow-gpu>=2.14.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    keywords=[
        "trade-based money laundering", "TBML", "AML", "anti-money laundering",
        "machine learning", "XGBoost", "random forest", "isolation forest",
        "autoencoder", "anomaly detection", "SHAP", "explainable AI",
        "financial crime", "compliance", "RegTech", "FinTech",
        "cross-border finance", "trade finance", "FATF"
    ],
    entry_points={
        "console_scripts": [
            "tbml-run=main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
