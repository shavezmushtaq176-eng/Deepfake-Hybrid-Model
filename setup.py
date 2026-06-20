from setuptools import setup, find_packages
setup(
    name="deepfake-forensics",
    version="1.0.0",
    description="Hybrid Digital Forensic Framework for Multimodal Deepfake Detection",
    packages=find_packages(exclude=["tests", "experiments", "scripts"]),
    python_requires=">=3.9",
)
