#!/usr/bin/env python3
"""
TruthShield CLI - Command Line Interface for Platform Management
"""
import click
import json
import sys
from pathlib import Path
from truthshield.ai_engines.model_trainer import ModelTrainer
from truthshield.ai_engines.dataset_manager import DatasetManager
from truthshield.ai_engines.vector_store import VectorStore


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """TruthShield AI Platform - Command Line Interface"""
    pass


# ============================================
# Dataset Management Commands
# ============================================

@cli.group()
def dataset():
    """Dataset management commands"""
    pass


@dataset.command()
@click.argument('name')
@click.argument('source_path')
@click.option('--type', 'dataset_type', required=True, 
              type=click.Choice(['text', 'image', 'video', 'audio']))
@click.option('--description', default='', help='Dataset description')
def ingest(name, source_path, dataset_type, description):
    """Ingest a new dataset"""
    manager = DatasetManager()
    
    try:
        metadata = manager.ingest_dataset(name, source_path, dataset_type, description)
        click.echo(f"✅ Dataset '{name}' ingested successfully")
        click.echo(json.dumps(metadata, indent=2))
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@dataset.command()
@click.argument('name')
def validate(name):
    """Validate a dataset"""
    manager = DatasetManager()
    
    try:
        report = manager.validate_dataset(name)
        
        if report['is_valid']:
            click.echo(f"✅ Dataset '{name}' is valid")
        else:
            click.echo(f"❌ Dataset '{name}' validation failed")
        
        click.echo(json.dumps(report, indent=2))
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@dataset.command()
def list():
    """List all datasets"""
    manager = DatasetManager()
    
    datasets = manager.list_datasets()
    
    if not datasets:
        click.echo("No datasets found")
        return
    
    click.echo(f"\n{'Name':<20} {'Type':<10} {'Status':<15} {'Files':<10}")
    click.echo("-" * 60)
    
    for ds in datasets:
        click.echo(f"{ds['name']:<20} {ds['type']:<10} {ds['status']:<15} {ds['file_count']:<10}")


@dataset.command()
@click.argument('name')
def stats(name):
    """Get dataset statistics"""
    manager = DatasetManager()
    
    try:
        stats = manager.get_dataset_statistics(name)
        click.echo(json.dumps(stats, indent=2))
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


# ============================================
# Model Training Commands
# ============================================

@cli.group()
def model():
    """Model training and management commands"""
    pass


@model.command()
@click.argument('train_data_path')
@click.argument('val_data_path')
@click.option('--epochs', default=3, help='Number of training epochs')
@click.option('--batch-size', default=16, help='Batch size')
@click.option('--learning-rate', default=2e-5, help='Learning rate')
def train_fake_news(train_data_path, val_data_path, epochs, batch_size, learning_rate):
    """Train fake news detection model"""
    trainer = ModelTrainer()
    
    click.echo("Loading training data...")
    with open(train_data_path, 'r') as f:
        train_data = json.load(f)
    
    with open(val_data_path, 'r') as f:
        val_data = json.load(f)
    
    click.echo(f"Training with {len(train_data)} samples...")
    
    try:
        result = trainer.train_fake_news_classifier(
            train_data=train_data,
            val_data=val_data,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate
        )
        
        click.echo(f"✅ Model trained successfully")
        click.echo(f"   Model path: {result['model_path']}")
        click.echo(f"   Metrics: {json.dumps(result['metrics'], indent=2)}")
    except Exception as e:
        click.echo(f"❌ Training failed: {e}", err=True)
        sys.exit(1)


@model.command()
def list():
    """List all trained models"""
    trainer = ModelTrainer()
    
    models = trainer.list_models()
    
    if not models:
        click.echo("No trained models found")
        return
    
    click.echo(f"\n{'Model Name':<40} {'Type':<20} {'Timestamp':<20}")
    click.echo("-" * 85)
    
    for model in models:
        click.echo(f"{model['model_name']:<40} {model['model_type']:<20} {model['timestamp']:<20}")


# ============================================
# Vector Store Commands
# ============================================

@cli.group()
def vector():
    """Vector database management commands"""
    pass


@vector.command()
def stats():
    """Get vector store statistics"""
    store = VectorStore()
    
    stats = store.get_collection_stats()
    click.echo(json.dumps(stats, indent=2))


@vector.command()
@click.argument('collection', type=click.Choice(['text', 'image', 'video']))
@click.confirmation_option(prompt='Are you sure you want to clear this collection?')
def clear(collection):
    """Clear a vector collection"""
    store = VectorStore()
    
    try:
        store.clear_collection(collection)
        click.echo(f"✅ Collection '{collection}' cleared")
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


# ============================================
# System Commands
# ============================================

@cli.command()
def health():
    """Check system health"""
    import requests
    
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        response.raise_for_status()
        
        health = response.json()
        
        click.echo("System Health:")
        click.echo(f"  Status: {health['status']}")
        click.echo(f"  CPU: {health['cpu_percent']:.1f}%")
        click.echo(f"  Memory: {health['memory_percent']:.1f}%")
        click.echo(f"  GPU Available: {health['gpu_available']}")
        
        if health['gpu_available']:
            click.echo(f"  GPU Count: {health['gpu_count']}")
    except requests.exceptions.ConnectionError:
        click.echo("❌ Cannot connect to TruthShield API. Is it running?", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('file_path')
def analyze(file_path):
    """Analyze a file"""
    import requests
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        click.echo(f"❌ File not found: {file_path}", err=True)
        sys.exit(1)
    
    click.echo(f"Uploading {file_path.name}...")
    
    try:
        with open(file_path, 'rb') as f:
            files = {'file': (file_path.name, f)}
            response = requests.post("http://localhost:8000/upload", files=files)
            response.raise_for_status()
        
        upload_result = response.json()
        job_id = upload_result['job_id']
        
        click.echo(f"✅ Upload successful (Job ID: {job_id})")
        click.echo("Waiting for analysis...")
        
        # Poll for results
        import time
        max_attempts = 60
        
        for attempt in range(max_attempts):
            time.sleep(2)
            
            result_response = requests.get(f"http://localhost:8000/result/{job_id}")
            if result_response.status_code == 200:
                result = result_response.json()
                analysis = json.loads(result['result']) if isinstance(result['result'], str) else result['result']
                
                agg = analysis.get('aggregated_analysis', {})
                
                click.echo("\n" + "="*60)
                click.echo("Analysis Results")
                click.echo("="*60)
                click.echo(f"Authenticity Score: {agg.get('aggregated_authenticity_score', 0)*100:.1f}%")
                click.echo(f"Risk Level: {agg.get('risk_level', 'Unknown')}")
                click.echo(f"Threat: {agg.get('threat_classification', 'Unknown')}")
                click.echo(f"Engines Analyzed: {agg.get('engines_analyzed', 0)}")
                click.echo(f"\nExplanation: {agg.get('explanation', 'N/A')}")
                
                return
        
        click.echo("⚠️  Analysis timeout", err=True)
        sys.exit(1)
        
    except requests.exceptions.ConnectionError:
        click.echo("❌ Cannot connect to TruthShield API. Is it running?", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@cli.command()
def version():
    """Show version information"""
    click.echo("TruthShield AI Platform")
    click.echo("Version: 1.0.0")
    click.echo("Python: " + sys.version.split()[0])


if __name__ == '__main__':
    cli()
