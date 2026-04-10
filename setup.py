from setuptools import setup, find_packages

setup(
    name="dlm-speculative-decoding",
    version="0.1.0",
    description="Speculative Decoding with Diffusion Language Model Drafters",
    author="Lingjie Chen",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.40.0",
        "accelerate>=1.0.0",
        "datasets>=2.0.0",
        "pyyaml>=6.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scipy>=1.10.0",
        "tqdm>=4.65.0",
    ],
)
