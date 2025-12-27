#!/usr/bin/env python3
"""
Generate comprehensive reports for ML-based repair quality analysis
Supports multiple output formats: JSON, Markdown, HTML
"""
import numpy as np
import json
import os
import argparse
from datetime import datetime
from typing import Dict, Any, List, Optional
import warnings
warnings.filterwarnings('ignore')

from utils import (print_header, print_section, print_success, print_info,
                  print_error, load_json, ensure_dir)
import config


class ReportGenerator:
    """Generate analysis reports in various formats"""
    
    def __init__(self, output_dir: str = None):
        self.output_dir = output_dir or config.OUTPUT_DIR
        ensure_dir(self.output_dir)
        
    def generate_training_report(self, 
                                training_results: Dict[str, Any],
                                format: str = 'markdown') -> str:
        """
        Generate training report
        
        Args:
            training_results: Dictionary with training metrics and info
            format: Output format ('json', 'markdown', 'html')
            
        Returns:
            Path to generated report
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == 'json':
            return self._generate_json_report(training_results, 
                                             f'training_report_{timestamp}.json')
        elif format == 'markdown':
            return self._generate_markdown_training_report(training_results, 
                                                          f'training_report_{timestamp}.md')
        elif format == 'html':
            return self._generate_html_training_report(training_results, 
                                                       f'training_report_{timestamp}.html')
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def generate_evaluation_report(self,
                                   eval_results: Dict[str, Any],
                                   format: str = 'markdown') -> str:
        """Generate evaluation report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == 'json':
            return self._generate_json_report(eval_results,
                                             f'evaluation_report_{timestamp}.json')
        elif format == 'markdown':
            return self._generate_markdown_evaluation_report(eval_results,
                                                            f'evaluation_report_{timestamp}.md')
        elif format == 'html':
            return self._generate_html_evaluation_report(eval_results,
                                                         f'evaluation_report_{timestamp}.html')
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def generate_prediction_report(self,
                                   pred_results: Dict[str, Any],
                                   format: str = 'markdown') -> str:
        """Generate prediction report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == 'json':
            return self._generate_json_report(pred_results,
                                             f'prediction_report_{timestamp}.json')
        elif format == 'markdown':
            return self._generate_markdown_prediction_report(pred_results,
                                                            f'prediction_report_{timestamp}.md')
        elif format == 'html':
            return self._generate_html_prediction_report(pred_results,
                                                         f'prediction_report_{timestamp}.html')
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def generate_comparison_report(self,
                                   comparison_results: Dict[str, Any],
                                   format: str = 'markdown') -> str:
        """Generate ML vs Traditional comparison report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == 'json':
            return self._generate_json_report(comparison_results,
                                             f'comparison_report_{timestamp}.json')
        elif format == 'markdown':
            return self._generate_markdown_comparison_report(comparison_results,
                                                            f'comparison_report_{timestamp}.md')
        elif format == 'html':
            return self._generate_html_comparison_report(comparison_results,
                                                         f'comparison_report_{timestamp}.html')
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    # JSON Report Generation
    def _generate_json_report(self, data: Dict[str, Any], filename: str) -> str:
        """Generate JSON report"""
        filepath = os.path.join(self.output_dir, filename)
        
        # Add metadata
        report = {
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'generator': 'ML Repair Quality Analyzer',
                'version': '1.0.0'
            },
            'data': data
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        return filepath
    
    # Markdown Report Generation
    def _generate_markdown_training_report(self, results: Dict[str, Any], 
                                          filename: str) -> str:
        """Generate markdown training report"""
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            f.write("# ML Model Training Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Training Configuration
            f.write("## Training Configuration\n\n")
            if 'config' in results:
                for key, value in results['config'].items():
                    f.write(f"- **{key}:** {value}\n")
            f.write("\n")
            
            # Model Performance
            f.write("## Model Performance\n\n")
            if 'metrics' in results:
                f.write("| Metric | Value |\n")
                f.write("|--------|-------|\n")
                for metric, value in results['metrics'].items():
                    if isinstance(value, float):
                        f.write(f"| {metric} | {value:.4f} |\n")
                    else:
                        f.write(f"| {metric} | {value} |\n")
            f.write("\n")
            
            # Training History
            if 'history' in results:
                f.write("## Training History\n\n")
                f.write("Training completed successfully.\n")
                if 'epochs' in results['history']:
                    f.write(f"- Total epochs: {results['history']['epochs']}\n")
                if 'best_epoch' in results['history']:
                    f.write(f"- Best epoch: {results['history']['best_epoch']}\n")
            f.write("\n")
            
            # Model Info
            if 'model_info' in results:
                f.write("## Model Information\n\n")
                for key, value in results['model_info'].items():
                    f.write(f"- **{key}:** {value}\n")
            f.write("\n")
            
            f.write("---\n")
            f.write("*Report generated by ML Repair Quality Analyzer*\n")
        
        return filepath
    
    def _generate_markdown_evaluation_report(self, results: Dict[str, Any],
                                            filename: str) -> str:
        """Generate markdown evaluation report"""
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            f.write("# Model Evaluation Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Model Info
            if 'model_path' in results:
                f.write(f"**Model:** `{results['model_path']}`\n\n")
            
            # Performance Metrics
            f.write("## Performance Metrics\n\n")
            if 'metrics' in results:
                f.write("| Metric | Train | Test |\n")
                f.write("|--------|-------|------|\n")
                for metric in ['mae', 'rmse', 'r2']:
                    train_val = results['metrics'].get(f'train_{metric}', 'N/A')
                    test_val = results['metrics'].get(f'test_{metric}', 'N/A')
                    if isinstance(train_val, float):
                        train_val = f"{train_val:.4f}"
                    if isinstance(test_val, float):
                        test_val = f"{test_val:.4f}"
                    f.write(f"| {metric.upper()} | {train_val} | {test_val} |\n")
            f.write("\n")
            
            # Per-Output Metrics
            if 'per_output_metrics' in results:
                f.write("## Per-Output Performance\n\n")
                outputs = ['overall_score', 'frequency_recovery', 'mode_shape_match', 'damping_recovery']
                f.write("| Output | MAE | RMSE | R² |\n")
                f.write("|--------|-----|------|----|\n")
                for output in outputs:
                    if output in results['per_output_metrics']:
                        metrics = results['per_output_metrics'][output]
                        mae = metrics.get('mae', 0)
                        rmse = metrics.get('rmse', 0)
                        r2 = metrics.get('r2', 0)
                        f.write(f"| {output.replace('_', ' ').title()} | {mae:.4f} | {rmse:.4f} | {r2:.4f} |\n")
            f.write("\n")
            
            f.write("---\n")
            f.write("*Report generated by ML Repair Quality Analyzer*\n")
        
        return filepath
    
    def _generate_markdown_prediction_report(self, results: Dict[str, Any],
                                            filename: str) -> str:
        """Generate markdown prediction report"""
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            f.write("# Repair Quality Prediction Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Overall Assessment
            f.write("## Overall Assessment\n\n")
            f.write(f"**Quality Score:** {results.get('overall_score', 0):.4f}\n")
            f.write(f"**Interpretation:** {results.get('interpretation', 'Unknown')}\n\n")
            
            # Detailed Scores
            f.write("## Detailed Scores\n\n")
            f.write("| Metric | Score |\n")
            f.write("|--------|-------|\n")
            f.write(f"| Overall Quality | {results.get('overall_score', 0):.4f} |\n")
            f.write(f"| Frequency Recovery | {results.get('frequency_recovery', 0):.4f} |\n")
            f.write(f"| Mode Shape Match | {results.get('mode_shape_match', 0):.4f} |\n")
            f.write(f"| Damping Recovery | {results.get('damping_recovery', 0):.4f} |\n")
            f.write("\n")
            
            # Modal Parameters
            if 'modal_parameters' in results:
                f.write("## Modal Parameters\n\n")
                for state in ['original', 'damaged', 'repaired']:
                    if state in results['modal_parameters']:
                        f.write(f"### {state.title()} State\n\n")
                        params = results['modal_parameters'][state]
                        
                        if 'frequencies' in params:
                            freqs = params['frequencies']
                            if isinstance(freqs, list):
                                f.write(f"**Frequencies (Hz):** {', '.join([f'{f:.2f}' for f in freqs[:5]])}\n")
                        
                        if 'damping' in params:
                            damps = params['damping']
                            if isinstance(damps, list):
                                f.write(f"**Damping Ratios:** {', '.join([f'{d:.4f}' for d in damps[:5]])}\n")
                        f.write("\n")
            
            # Recommendations
            f.write("## Recommendations\n\n")
            score = results.get('overall_score', 0)
            if score >= 0.95:
                f.write("✓ Excellent repair quality. Structure meets all performance criteria.\n")
            elif score >= 0.85:
                f.write("✓ Very good repair quality. Minor deviations within acceptable range.\n")
            elif score >= 0.70:
                f.write("⚠ Good repair quality. Consider monitoring for potential issues.\n")
            elif score >= 0.50:
                f.write("⚠ Fair repair quality. Further inspection recommended.\n")
            else:
                f.write("✗ Poor repair quality. Immediate attention required.\n")
            f.write("\n")
            
            f.write("---\n")
            f.write("*Report generated by ML Repair Quality Analyzer*\n")
        
        return filepath
    
    def _generate_markdown_comparison_report(self, results: Dict[str, Any],
                                            filename: str) -> str:
        """Generate markdown comparison report"""
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            f.write("# ML vs Traditional Approach Comparison\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Score Comparison
            f.write("## Score Comparison\n\n")
            f.write("| Metric | ML Prediction | Traditional | Difference |\n")
            f.write("|--------|---------------|-------------|------------|\n")
            
            ml_scores = results.get('ml_scores', {})
            trad_scores = results.get('traditional_scores', {})
            
            for metric in ['overall_score', 'frequency_recovery', 'mode_shape_match', 'damping_recovery']:
                ml_val = ml_scores.get(metric, 0)
                trad_val = trad_scores.get(metric, 0)
                diff = ml_val - trad_val
                f.write(f"| {metric.replace('_', ' ').title()} | {ml_val:.4f} | {trad_val:.4f} | {diff:+.4f} |\n")
            f.write("\n")
            
            # Analysis
            f.write("## Analysis\n\n")
            avg_diff = np.mean([abs(ml_scores.get(k, 0) - trad_scores.get(k, 0)) 
                               for k in ['overall_score', 'frequency_recovery', 
                                        'mode_shape_match', 'damping_recovery']])
            
            f.write(f"**Average Absolute Difference:** {avg_diff:.4f}\n\n")
            
            if avg_diff < 0.05:
                f.write("The ML model predictions closely match the traditional approach, ")
                f.write("suggesting good agreement between methods.\n")
            elif avg_diff < 0.10:
                f.write("The ML model shows moderate differences from the traditional approach. ")
                f.write("This may indicate the ML model has learned additional patterns.\n")
            else:
                f.write("Significant differences detected between ML and traditional approaches. ")
                f.write("Further investigation recommended.\n")
            f.write("\n")
            
            f.write("---\n")
            f.write("*Report generated by ML Repair Quality Analyzer*\n")
        
        return filepath
    
    # HTML Report Generation (simplified versions)
    def _generate_html_training_report(self, results: Dict[str, Any],
                                      filename: str) -> str:
        """Generate HTML training report"""
        filepath = os.path.join(self.output_dir, filename)
        
        html_content = self._create_html_wrapper(
            "ML Model Training Report",
            self._training_results_to_html(results)
        )
        
        with open(filepath, 'w') as f:
            f.write(html_content)
        
        return filepath
    
    def _generate_html_evaluation_report(self, results: Dict[str, Any],
                                        filename: str) -> str:
        """Generate HTML evaluation report"""
        filepath = os.path.join(self.output_dir, filename)
        
        html_content = self._create_html_wrapper(
            "Model Evaluation Report",
            self._evaluation_results_to_html(results)
        )
        
        with open(filepath, 'w') as f:
            f.write(html_content)
        
        return filepath
    
    def _generate_html_prediction_report(self, results: Dict[str, Any],
                                        filename: str) -> str:
        """Generate HTML prediction report"""
        filepath = os.path.join(self.output_dir, filename)
        
        html_content = self._create_html_wrapper(
            "Repair Quality Prediction Report",
            self._prediction_results_to_html(results)
        )
        
        with open(filepath, 'w') as f:
            f.write(html_content)
        
        return filepath
    
    def _generate_html_comparison_report(self, results: Dict[str, Any],
                                        filename: str) -> str:
        """Generate HTML comparison report"""
        filepath = os.path.join(self.output_dir, filename)
        
        html_content = self._create_html_wrapper(
            "ML vs Traditional Comparison Report",
            self._comparison_results_to_html(results)
        )
        
        with open(filepath, 'w') as f:
            f.write(html_content)
        
        return filepath
    
    # HTML Helper Methods
    def _create_html_wrapper(self, title: str, body_content: str) -> str:
        """Create HTML document wrapper"""
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .metric {{
            font-weight: bold;
            color: #2c3e50;
        }}
        .value {{
            color: #27ae60;
        }}
        .timestamp {{
            color: #7f8c8d;
            font-style: italic;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            color: #7f8c8d;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{title}</h1>
        <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        {body_content}
        <div class="footer">
            <p>Report generated by ML Repair Quality Analyzer</p>
        </div>
    </div>
</body>
</html>"""
    
    def _training_results_to_html(self, results: Dict[str, Any]) -> str:
        """Convert training results to HTML"""
        html = "<h2>Training Metrics</h2>\n"
        html += "<table>\n<tr><th>Metric</th><th>Value</th></tr>\n"
        
        if 'metrics' in results:
            for metric, value in results['metrics'].items():
                if isinstance(value, float):
                    html += f"<tr><td class='metric'>{metric}</td><td class='value'>{value:.4f}</td></tr>\n"
                else:
                    html += f"<tr><td class='metric'>{metric}</td><td class='value'>{value}</td></tr>\n"
        
        html += "</table>\n"
        return html
    
    def _evaluation_results_to_html(self, results: Dict[str, Any]) -> str:
        """Convert evaluation results to HTML"""
        html = "<h2>Performance Metrics</h2>\n"
        html += "<table>\n<tr><th>Metric</th><th>Train</th><th>Test</th></tr>\n"
        
        if 'metrics' in results:
            for metric in ['mae', 'rmse', 'r2']:
                train_val = results['metrics'].get(f'train_{metric}', 'N/A')
                test_val = results['metrics'].get(f'test_{metric}', 'N/A')
                if isinstance(train_val, float):
                    train_val = f"{train_val:.4f}"
                if isinstance(test_val, float):
                    test_val = f"{test_val:.4f}"
                html += f"<tr><td class='metric'>{metric.upper()}</td><td>{train_val}</td><td>{test_val}</td></tr>\n"
        
        html += "</table>\n"
        return html
    
    def _prediction_results_to_html(self, results: Dict[str, Any]) -> str:
        """Convert prediction results to HTML"""
        html = f"<h2>Overall Assessment</h2>\n"
        html += f"<p><strong>Quality Score:</strong> <span class='value'>{results.get('overall_score', 0):.4f}</span></p>\n"
        html += f"<p><strong>Interpretation:</strong> {results.get('interpretation', 'Unknown')}</p>\n"
        
        html += "<h2>Detailed Scores</h2>\n"
        html += "<table>\n<tr><th>Metric</th><th>Score</th></tr>\n"
        html += f"<tr><td class='metric'>Overall Quality</td><td class='value'>{results.get('overall_score', 0):.4f}</td></tr>\n"
        html += f"<tr><td class='metric'>Frequency Recovery</td><td class='value'>{results.get('frequency_recovery', 0):.4f}</td></tr>\n"
        html += f"<tr><td class='metric'>Mode Shape Match</td><td class='value'>{results.get('mode_shape_match', 0):.4f}</td></tr>\n"
        html += f"<tr><td class='metric'>Damping Recovery</td><td class='value'>{results.get('damping_recovery', 0):.4f}</td></tr>\n"
        html += "</table>\n"
        
        return html
    
    def _comparison_results_to_html(self, results: Dict[str, Any]) -> str:
        """Convert comparison results to HTML"""
        html = "<h2>Score Comparison</h2>\n"
        html += "<table>\n<tr><th>Metric</th><th>ML Prediction</th><th>Traditional</th><th>Difference</th></tr>\n"
        
        ml_scores = results.get('ml_scores', {})
        trad_scores = results.get('traditional_scores', {})
        
        for metric in ['overall_score', 'frequency_recovery', 'mode_shape_match', 'damping_recovery']:
            ml_val = ml_scores.get(metric, 0)
            trad_val = trad_scores.get(metric, 0)
            diff = ml_val - trad_val
            metric_name = metric.replace('_', ' ').title()
            html += f"<tr><td class='metric'>{metric_name}</td>"
            html += f"<td>{ml_val:.4f}</td><td>{trad_val:.4f}</td>"
            html += f"<td>{diff:+.4f}</td></tr>\n"
        
        html += "</table>\n"
        return html


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Generate analysis reports')
    
    parser.add_argument('--results', type=str, required=True,
                       help='Path to results JSON file')
    parser.add_argument('--type', type=str, required=True,
                       choices=['training', 'evaluation', 'prediction', 'comparison'],
                       help='Type of report to generate')
    parser.add_argument('--format', type=str, default='markdown',
                       choices=['json', 'markdown', 'html'],
                       help='Output format')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for reports')
    
    return parser.parse_args()


def main():
    """Main report generation pipeline"""
    args = parse_args()
    
    print_header("Report Generator")
    
    # Load results
    print_section("Loading Results")
    results = load_json(args.results)
    
    # Generate report
    print_section(f"Generating {args.type.title()} Report")
    generator = ReportGenerator(output_dir=args.output_dir)
    
    if args.type == 'training':
        report_path = generator.generate_training_report(results, format=args.format)
    elif args.type == 'evaluation':
        report_path = generator.generate_evaluation_report(results, format=args.format)
    elif args.type == 'prediction':
        report_path = generator.generate_prediction_report(results, format=args.format)
    elif args.type == 'comparison':
        report_path = generator.generate_comparison_report(results, format=args.format)
    else:
        print_error(f"Unknown report type: {args.type}")
        return
    
    print_success(f"Report generated: {report_path}")


if __name__ == '__main__':
    main()
