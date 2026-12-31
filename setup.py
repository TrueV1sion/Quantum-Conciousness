from pathlib import Path
from setuptools import setup, find_packages

setup(
    name="quantum_consciousness",
    version="0.2.0a1",
    packages=find_packages(include=["src", "src.*", "qc_runtime"]) + ["plugins"],
    py_modules=["quantum_processor", "quantum_simulation", "llm_adapter", "config",
                "utils", "processors", "exceptions", "bridge", "consciousness_attention",
                "quantum_llm", "quantum_llm_trainer", "pathways", "server",
                "enhanced_quantum_agent", "streaming_processor"],
    install_requires=[
        "torch>=2.5", "transformers>=4.57.1,<4.58", "numpy>=1.26", "scipy>=1.10",
    ],
    extras_require={
        "simulator": ["qiskit==0.45.3", "qiskit-aer==0.13.3", "numpy<2"],
        "service": ["fastapi>=0.115,<1", "pydantic>=2,<3", "uvicorn>=0.31"],
        "checks": ["pytest>=8.3", "pytest-asyncio>=0.25", "httpx>=0.27,<1"],
        "legacy": ["torchvision", "torchaudio", "networkx>=2.6", "matplotlib>=3.4",
                   "celery", "redis", "plotly", "websockets", "pandas", "yfinance"],
    },
    description="Experimental state transfer, causal readout and circuit simulation",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/TrueV1sion/Quantum-Conciousness",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
    ],
    python_requires=">=3.10",
)
