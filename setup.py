from setuptools import setup, find_packages

setup(
    name="quant_pnl",
    version="0.1.0",
    description="A trading strategy PNL analysis toolkit",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "matplotlib",
        "seaborn",
        "empyrical"
    ],
    python_requires='>=3.7',
)