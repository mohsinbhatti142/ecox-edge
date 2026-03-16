from setuptools import setup, find_packages

setup(
    name="ecox_edge",
    version="1.0.0",
    description=(
        "EcoX-Edge: Explainable and Energy-Aware Edge AI Framework "
        "for Predictive Maintenance"
    ),
    author="Mohsin Sheraz",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "pandas>=2.0.0",
        "h5py>=3.9.0",
        "shap>=0.43.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
    ],
)
