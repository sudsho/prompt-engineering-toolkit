from setuptools import find_packages, setup


with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()


setup(
    name="prompt-engineering-toolkit",
    version="0.0.1",
    description="A small toolkit for prompt templating, batch eval, and A/B comparison of LLM prompts.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Sudhanshu Srivastava",
    license="MIT",
    packages=find_packages(include=["src", "src.*"]),
    package_dir={"": "."},
    python_requires=">=3.10",
    install_requires=[
        "openai==0.27.4",
        "anthropic==0.2.10",
        "jinja2==3.1.2",
        "click==8.1.3",
        "pydantic==1.10.7",
        "sqlmodel==0.0.8",
        "httpx==0.23.3",
        "rich==13.3.4",
        "scikit-learn==1.2.2",
        "numpy==1.24.3",
        "pyyaml==6.0",
    ],
    entry_points={
        "console_scripts": [
            "pet = src.cli:cli",
        ],
    },
)
