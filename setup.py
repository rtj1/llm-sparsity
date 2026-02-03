from setuptools import setup, find_packages

setup(
    name="llm-sparsity",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
        ],
    },
    python_requires=">=3.8",
    author="Tharun Jagarlamudi",
    description="LLM weight sparsification and pruning techniques",
    url="https://github.com/rtj1/llm-sparsity",
)
