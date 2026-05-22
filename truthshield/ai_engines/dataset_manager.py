"""
Dataset Management Infrastructure
Handles dataset ingestion, validation, labeling, and preprocessing for AI training.
"""
import os
import json
import hashlib
from typing import Dict, List, Any, Optional
from pathlib import Path
import shutil
from datetime import datetime
import pandas as pd


class DatasetManager:
    """
    Centralized dataset management for AI training.
    
    Features:
    - Dataset ingestion
    - Data validation
    - Data labeling
    - Preprocessing
    - Version control
    - Statistics and reporting
    """
    
    def __init__(self, dataset_dir: str = "./datasets"):
        self.dataset_dir = Path(dataset_dir)
        self.dataset_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.raw_dir = self.dataset_dir / "raw"
        self.processed_dir = self.dataset_dir / "processed"
        self.labeled_dir = self.dataset_dir / "labeled"
        self.metadata_dir = self.dataset_dir / "metadata"
        
        for dir_path in [self.raw_dir, self.processed_dir, self.labeled_dir, self.metadata_dir]:
            dir_path.mkdir(exist_ok=True)
    
    def ingest_dataset(
        self,
        dataset_name: str,
        source_path: str,
        dataset_type: str,
        description: str = ""
    ) -> Dict[str, Any]:
        """
        Ingest a new dataset.
        
        Args:
            dataset_name: Name of the dataset
            source_path: Path to source data
            dataset_type: Type (text, image, video, audio)
            description: Dataset description
            
        Returns:
            Ingestion metadata
        """
        print(f"Ingesting dataset: {dataset_name}")
        
        # Create dataset directory
        dataset_path = self.raw_dir / dataset_name
        dataset_path.mkdir(exist_ok=True)
        
        # Copy data
        source = Path(source_path)
        if source.is_file():
            shutil.copy2(source, dataset_path / source.name)
            file_count = 1
        elif source.is_dir():
            shutil.copytree(source, dataset_path / source.name, dirs_exist_ok=True)
            file_count = len(list((dataset_path / source.name).rglob("*")))
        else:
            raise ValueError(f"Invalid source path: {source_path}")
        
        # Generate metadata
        metadata = {
            "dataset_name": dataset_name,
            "dataset_type": dataset_type,
            "description": description,
            "source_path": str(source_path),
            "ingestion_date": datetime.now().isoformat(),
            "file_count": file_count,
            "status": "ingested",
            "version": "1.0"
        }
        
        # Save metadata
        metadata_path = self.metadata_dir / f"{dataset_name}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Dataset ingested: {file_count} files")
        
        return metadata
    
    def validate_dataset(
        self,
        dataset_name: str,
        validation_rules: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Validate dataset integrity and quality.
        
        Args:
            dataset_name: Name of the dataset
            validation_rules: Custom validation rules
            
        Returns:
            Validation report
        """
        print(f"Validating dataset: {dataset_name}")
        
        dataset_path = self.raw_dir / dataset_name
        if not dataset_path.exists():
            raise ValueError(f"Dataset not found: {dataset_name}")
        
        # Load metadata
        metadata_path = self.metadata_dir / f"{dataset_name}_metadata.json"
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        # Validation checks
        issues = []
        warnings = []
        
        # Check file count
        actual_files = len(list(dataset_path.rglob("*")))
        expected_files = metadata.get("file_count", 0)
        
        if actual_files != expected_files:
            issues.append(f"File count mismatch: expected {expected_files}, found {actual_files}")
        
        # Check for empty files
        for file_path in dataset_path.rglob("*"):
            if file_path.is_file() and file_path.stat().st_size == 0:
                warnings.append(f"Empty file: {file_path.name}")
        
        # Check for duplicates
        file_hashes = {}
        duplicates = []
        
        for file_path in dataset_path.rglob("*"):
            if file_path.is_file():
                with open(file_path, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                
                if file_hash in file_hashes:
                    duplicates.append((file_path.name, file_hashes[file_hash]))
                else:
                    file_hashes[file_hash] = file_path.name
        
        if duplicates:
            warnings.append(f"Found {len(duplicates)} duplicate files")
        
        # Validation report
        validation_report = {
            "dataset_name": dataset_name,
            "validation_date": datetime.now().isoformat(),
            "is_valid": len(issues) == 0,
            "file_count": actual_files,
            "unique_files": len(file_hashes),
            "issues": issues,
            "warnings": warnings,
            "duplicate_count": len(duplicates)
        }
        
        # Update metadata
        metadata["validation"] = validation_report
        metadata["status"] = "validated" if validation_report["is_valid"] else "validation_failed"
        
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        if validation_report["is_valid"]:
            print(f"✅ Dataset validated: {actual_files} files, {len(warnings)} warnings")
        else:
            print(f"❌ Validation failed: {len(issues)} issues")
        
        return validation_report
    
    def create_labeled_dataset(
        self,
        dataset_name: str,
        labels: List[Dict[str, Any]],
        output_format: str = "json"
    ) -> str:
        """
        Create a labeled dataset from raw data.
        
        Args:
            dataset_name: Name of the dataset
            labels: List of label dictionaries
            output_format: Output format (json, csv, parquet)
            
        Returns:
            Path to labeled dataset
        """
        print(f"Creating labeled dataset: {dataset_name}")
        
        # Create output directory
        output_dir = self.labeled_dir / dataset_name
        output_dir.mkdir(exist_ok=True)
        
        # Save labels
        if output_format == "json":
            output_path = output_dir / "labels.json"
            with open(output_path, "w") as f:
                json.dump(labels, f, indent=2)
        
        elif output_format == "csv":
            output_path = output_dir / "labels.csv"
            df = pd.DataFrame(labels)
            df.to_csv(output_path, index=False)
        
        elif output_format == "parquet":
            output_path = output_dir / "labels.parquet"
            df = pd.DataFrame(labels)
            df.to_parquet(output_path, index=False)
        
        else:
            raise ValueError(f"Unsupported format: {output_format}")
        
        # Update metadata
        metadata_path = self.metadata_dir / f"{dataset_name}_metadata.json"
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        metadata["labeled"] = {
            "label_count": len(labels),
            "output_path": str(output_path),
            "output_format": output_format,
            "labeled_date": datetime.now().isoformat()
        }
        metadata["status"] = "labeled"
        
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Labeled dataset created: {len(labels)} labels")
        
        return str(output_path)
    
    def get_dataset_statistics(self, dataset_name: str) -> Dict[str, Any]:
        """Get statistics about a dataset."""
        metadata_path = self.metadata_dir / f"{dataset_name}_metadata.json"
        
        if not metadata_path.exists():
            raise ValueError(f"Dataset not found: {dataset_name}")
        
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        dataset_path = self.raw_dir / dataset_name
        
        stats = {
            "dataset_name": dataset_name,
            "dataset_type": metadata.get("dataset_type"),
            "status": metadata.get("status"),
            "file_count": metadata.get("file_count", 0),
            "ingestion_date": metadata.get("ingestion_date"),
            "version": metadata.get("version")
        }
        
        # Add validation stats if available
        if "validation" in metadata:
            stats["validation"] = metadata["validation"]
        
        # Add labeling stats if available
        if "labeled" in metadata:
            stats["labeled"] = metadata["labeled"]
        
        return stats
    
    def list_datasets(self) -> List[Dict[str, Any]]:
        """List all datasets with metadata."""
        datasets = []
        
        for metadata_file in self.metadata_dir.glob("*_metadata.json"):
            with open(metadata_file, "r") as f:
                metadata = json.load(f)
                datasets.append({
                    "name": metadata["dataset_name"],
                    "type": metadata["dataset_type"],
                    "status": metadata["status"],
                    "file_count": metadata.get("file_count", 0),
                    "ingestion_date": metadata.get("ingestion_date")
                })
        
        return sorted(datasets, key=lambda x: x.get("ingestion_date", ""), reverse=True)
    
    def export_dataset(
        self,
        dataset_name: str,
        output_path: str,
        include_labels: bool = True
    ) -> str:
        """
        Export dataset for training.
        
        Args:
            dataset_name: Name of the dataset
            output_path: Output directory path
            include_labels: Include labels if available
            
        Returns:
            Path to exported dataset
        """
        print(f"Exporting dataset: {dataset_name}")
        
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy raw data
        raw_path = self.raw_dir / dataset_name
        if raw_path.exists():
            shutil.copytree(raw_path, output_dir / "data", dirs_exist_ok=True)
        
        # Copy labels if requested
        if include_labels:
            labeled_path = self.labeled_dir / dataset_name
            if labeled_path.exists():
                shutil.copytree(labeled_path, output_dir / "labels", dirs_exist_ok=True)
        
        # Copy metadata
        metadata_path = self.metadata_dir / f"{dataset_name}_metadata.json"
        if metadata_path.exists():
            shutil.copy2(metadata_path, output_dir / "metadata.json")
        
        print(f"✅ Dataset exported to: {output_path}")
        
        return str(output_dir)


# Global dataset manager instance
dataset_manager = DatasetManager()
