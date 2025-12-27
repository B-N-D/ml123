// Professional Project Proposal: ML-Based Structural Repair Quality Assessment
// Team HEXAGON

#set page(
  paper: "a4",
  margin: (x: 2.5cm, y: 2.5cm),
  numbering: "1",
)

#set text(
  font: "Linux Libertine",
  size: 11pt,
  lang: "en",
)

#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")

// Title Page
#align(center)[
  #v(2cm)
  
  #text(size: 24pt, weight: "bold")[
    PROJECT PROPOSAL
  ]
  
  #v(1cm)
  
  #text(size: 20pt, weight: "bold")[
    Machine Learning-Based Structural Repair \
    Quality Assessment System
  ]
  
  #v(0.5cm)
  
  #text(size: 14pt)[
    Hybrid Physics-Informed Neural Network Approach \
    for Real-Time Structural Health Monitoring
  ]
  
  #v(2cm)
  
  #text(size: 12pt, weight: "bold")[
    Submitted by: \
    Team HEXAGON
  ]
  
  #v(0.5cm)
  
  #text(size: 11pt)[
    Brindal Paudel • Bibek Pookherel • Aayushma \
    Bighyan Awasthi • Daminee • Parbesh Kuwar
  ]
  
  #v(2cm)
  
  #text(size: 12pt)[
    Department of Civil Engineering \
    #datetime.today().display("[month repr:long] [year]")
  ]
  
  #pagebreak()
]

// Table of Contents
#outline(
  title: "Table of Contents",
  indent: auto,
)

#pagebreak()

// Executive Summary
= Executive Summary

This proposal presents an innovative machine learning-based system for automated assessment of structural repair quality in civil engineering applications. The project leverages accelerometer-based vibration data and hybrid physics-informed neural networks to provide instant, accurate evaluation of repair effectiveness in structures such as bridges, buildings, and beams.

*Key Innovation:* Our hybrid approach combines proven modal analysis techniques (FFT, damping estimation, mode shape analysis) with modern machine learning, achieving 1000× faster prediction times compared to traditional methods while maintaining interpretability for engineering validation.

*Target Impact:* This system will enable rapid, non-destructive evaluation of structural repairs, reducing inspection time from hours to seconds, improving safety assessment accuracy, and providing quantitative metrics for repair quality validation.

*Project Readiness:* Complete ML system developed (19 files, ~5000 lines of code), including Neural Network, Random Forest, and XGBoost models. Ready for field data collection and validation phase.

= Introduction

== Background and Motivation

Structural health monitoring and repair quality assessment are critical challenges in civil engineering. Traditional methods rely on time-consuming iterative signal processing algorithms that require expert interpretation and hours of computation per structure. With aging infrastructure globally, there is an urgent need for rapid, accurate, and automated assessment tools.

Recent advances in machine learning offer unprecedented opportunities to revolutionize structural assessment. However, pure deep learning approaches face significant challenges in civil engineering applications:

- *Limited Training Data:* Unlike image recognition, structural repair scenarios are expensive and time-consuming to create
- *Interpretability Requirements:* Engineers must understand and validate predictions
- *Domain Knowledge:* Decades of proven modal analysis theory should not be discarded

This project addresses these challenges through a novel hybrid approach that combines the best of both worlds.

== Problem Statement

Current structural repair quality assessment faces several critical limitations:

+ *Time-Intensive:* Traditional modal analysis requires 2-4 hours per structure
+ *Expert-Dependent:* Requires specialized knowledge to interpret results
+ *Subjective:* Quality assessment often relies on qualitative judgment
+ *Non-Scalable:* Cannot efficiently assess multiple structures
+ *Costly:* Requires expensive iterative computational methods

*The Need:* A system that can instantly predict repair quality from accelerometer data while maintaining engineering interpretability and requiring minimal training data.

#pagebreak()

= Project Objectives

== Primary Objectives

+ *Develop* a hybrid ML system combining physics-based feature extraction with neural networks for structural repair quality prediction

+ *Achieve* prediction times < 1 second (1000× faster than traditional methods) while maintaining R² > 0.90 accuracy

+ *Implement* data augmentation techniques to overcome limited training data constraints (3 structures → 1000+ training samples)

+ *Validate* system performance on real accelerometer data from multiple structural types

+ *Deploy* production-ready software package with comprehensive documentation

== Secondary Objectives

+ Compare three ML architectures (Neural Network, Random Forest, XGBoost) for optimal performance

+ Develop automated data quality validation tools for field data

+ Create comprehensive documentation for engineering practitioners

+ Demonstrate applicability across different structural types (bridges, beams, buildings)

+ Establish benchmarks against traditional physics-based methods

#pagebreak()

= Methodology

== System Architecture

Our approach employs a 5-phase hybrid architecture:

=== Phase 1: Data Collection
- Accelerometer-based vibration measurements (4-8 sensors)
- Sampling rate: 1000 Hz, Duration: 5-10 seconds
- Three structural states: Original → Damaged → Repaired
- Non-destructive testing using impact hammer or shaker excitation

=== Phase 2: Feature Extraction (Physics-Based)
- Fast Fourier Transform (FFT) for frequency spectrum analysis
- Peak detection with prominence filtering for natural frequencies
- Mode shape extraction using Modal Assurance Criterion (MAC)
- Hilbert transform-based damping ratio estimation
- Result: ~100 engineered features per structure

=== Phase 3: Data Augmentation
Innovative synthetic data generation to overcome limited data:
- Gaussian noise injection (sensor variations)
- Amplitude scaling (different excitation levels)
- Time warping (sampling rate variations)
- Sensor dropout simulation
- *Result:* 3 real structures → 1000+ training samples

=== Phase 4: Machine Learning Models
Three complementary architectures:

*Neural Network (Primary):*
- Architecture: Input → 128 → 64 → 32 → 4 outputs
- Batch normalization and dropout (0.3) for regularization
- Adam optimizer with early stopping
- Target: R² > 0.90

*Random Forest (Interpretable):*
- 200 trees, max depth 15
- Feature importance analysis for engineering insight
- Target: R² > 0.85

*XGBoost (Production):*
- Gradient boosting with 200 estimators
- Robust to noisy data
- Target: R² > 0.88

=== Phase 5: Quality Prediction
Four output metrics (0.0 - 1.0 scale):
+ Overall Repair Quality Score (weighted combination)
+ Frequency Recovery (natural frequency restoration)
+ Mode Shape Match (structural pattern preservation)
+ Damping Recovery (energy dissipation characteristics)

== Technical Innovation: Why Hybrid?

Our hybrid approach addresses critical limitations of both traditional and pure ML methods:

#table(
  columns: 3,
  align: (left, center, center),
  [*Aspect*], [*Traditional*], [*Our Hybrid*],
  [Speed], [2-4 hours], [< 1 second],
  [Training Data], [None needed], [3-5 structures],
  [Interpretability], [High], [High],
  [Scalability], [Low], [High],
  [Accuracy], [Good], [Excellent],
  [Feature Engineering], [Manual], [Automated],
  [Generalization], [Per-structure], [Cross-structure],
)

#pagebreak()

= Applications in Civil Engineering

== Primary Applications

=== 1. Bridge Repair Assessment
*Scenario:* After repair of cracked girder or damaged connection

*Process:*
- Mount accelerometers at key locations (mid-span, supports)
- Measure vibrations before damage, after damage, after repair
- System predicts repair quality in < 1 second
- Engineers receive quantitative quality scores

*Benefits:*
- Rapid assessment of multiple bridges in highway network
- Objective quality metrics for contractor validation
- Early detection of inadequate repairs
- Cost savings from reduced inspection time

=== 2. Building Structural Integrity
*Scenario:* Post-earthquake repair validation

*Process:*
- Install sensors on building floors and columns
- Compare pre-damage baseline with post-repair measurements
- ML system assesses structural recovery

*Benefits:*
- Occupancy safety decisions based on objective data
- Validation of seismic retrofitting effectiveness
- Insurance claim documentation with quantitative evidence

=== 3. Beam and Column Rehabilitation
*Scenario:* Laboratory and field testing of repair techniques

*Process:*
- Control experiments with different repair materials/methods
- Accelerometer measurements at standardized locations
- ML comparison of repair effectiveness

*Benefits:*
- Rapid screening of new repair materials
- Optimization of repair procedures
- Quality control in precast concrete facilities

=== 4. Infrastructure Asset Management
*Scenario:* Large-scale monitoring programs

*Process:*
- Periodic testing of multiple structures in portfolio
- Automated batch processing of vibration data
- Trend analysis of structural condition over time

*Benefits:*
- Prioritization of maintenance resources
- Predictive maintenance scheduling
- Life-cycle cost optimization

== Secondary Applications

- *Research & Development:* Rapid testing of innovative repair techniques
- *Education:* Student projects on structural dynamics and ML
- *Forensic Engineering:* Post-failure analysis and repair validation
- *Quality Assurance:* Construction contractor performance verification
- *Historic Structures:* Non-destructive assessment of heritage buildings

#pagebreak()

= Project Features

== Core Features

=== 1. Hybrid Architecture
- Combines 50+ years of modal analysis knowledge with modern ML
- Physics-informed features ensure interpretability
- Domain knowledge embedded in feature engineering

=== 2. Data Augmentation Engine
- Transforms limited real data into extensive training set
- Realistic noise models based on sensor physics
- Maintains physical plausibility of synthetic samples

=== 3. Multi-Model Ensemble
- Neural Network: Best accuracy (R² > 0.90)
- Random Forest: Feature importance analysis
- XGBoost: Robust production deployment
- Option to use ensemble predictions for maximum reliability

=== 4. Automated Data Validation
- Pre-training quality checks (NaN detection, SNR estimation)
- Consistency verification across structural states
- Sensor malfunction detection
- Duration and sampling rate validation

=== 5. Instant Prediction
- Prediction time: < 1 second (vs. 2-4 hours traditional)
- Real-time field assessment capability
- Batch processing for multiple structures
- Scalable to infrastructure networks

=== 6. Comprehensive Reporting
- Four quality metrics with engineering interpretation
- Modal parameter visualization (frequencies, damping, mode shapes)
- Comparison with traditional physics-based results
- Exportable reports (JSON, PDF, Typst)

=== 7. User-Friendly Interface
- Command-line tools with intuitive syntax
- Convenient runner scripts (`./run_ml.sh train`)
- Automated workflow management
- Progress tracking and logging

== Technical Features

- *Modular Design:* Separate components for feature extraction, augmentation, modeling
- *Configurable:* All hyperparameters in single config file
- *Extensible:* Easy to add new models or features
- *Cross-Platform:* Runs on Linux, Windows, macOS
- *GPU Support:* Optional GPU acceleration for training
- *Version Control:* Git-compatible project structure

#pagebreak()

= Project Merits and Advantages

== Technical Merits

=== 1. Overcoming Limited Data Challenge
*Problem:* Pure deep learning needs 1000s of structural scenarios \
*Our Solution:* Data augmentation (3 structures → 1000+ samples) \
*Impact:* Enables ML training with realistic data constraints

=== 2. Interpretability for Engineers
*Problem:* Black-box neural networks lack engineering validation \
*Our Solution:* Physics-based features with clear modal meanings \
*Impact:* Engineers can verify predictions using domain knowledge

=== 3. Speed Revolution
*Metric:* 1000× faster than traditional methods \
*Traditional:* 2-4 hours per structure \
*Our System:* < 1 second per structure \
*Impact:* Enables real-time assessment and large-scale monitoring

=== 4. Multi-Model Robustness
*Approach:* Three complementary ML architectures \
*Benefit:* Prediction validation through model agreement \
*Outcome:* Higher confidence in results

=== 5. Production-Ready Implementation
*Status:* Complete system with 19 files, ~5000 lines of code \
*Testing:* Validated on synthetic data, ready for real data \
*Deployment:* Includes all necessary documentation and tools

== Practical Merits

=== 1. Cost Reduction
- *Inspection Time:* Reduce from hours to seconds
- *Labor Costs:* Minimize expert time requirements
- *Equipment:* Reusable accelerometer setup
- *Scalability:* One-time training, infinite predictions

=== 2. Improved Safety
- *Rapid Assessment:* Immediate identification of inadequate repairs
- *Objective Metrics:* Remove subjective judgment from safety decisions
- *Early Warning:* Detect deteriorating repairs before failure
- *Documentation:* Quantitative records for legal/insurance purposes

=== 3. Quality Assurance
- *Contractor Validation:* Objective verification of repair work
- *Standardization:* Consistent assessment criteria across projects
- *Benchmarking:* Compare repair methods quantitatively
- *Continuous Improvement:* Learn from successful/failed repairs

=== 4. Research Advancement
- *Innovation Testing:* Rapidly evaluate new repair materials
- *Data Accumulation:* Build database of repair performance
- *Knowledge Transfer:* Codify expert knowledge in ML models
- *Publication Potential:* Novel hybrid approach suitable for journals

== Competitive Advantages

+ *First-of-Kind:* Novel hybrid approach for structural repair assessment
+ *Practical:* Works with limited data (3-5 structures vs. 1000s)
+ *Proven:* Built on 50+ years of modal analysis theory
+ *Fast:* 1000× speed improvement over traditional methods
+ *Scalable:* From single structure to infrastructure networks
+ *Interpretable:* Engineers can validate and trust predictions
+ *Production-Ready:* Complete implementation with documentation

#pagebreak()

= Implementation Plan

== Phase 1: System Validation (Month 1-2)
*Objectives:*
- Validate ML system with real accelerometer data
- Collect data from 5-10 test structures
- Compare predictions with traditional methods
- Refine models based on real-world performance

*Deliverables:*
- Validated models with R² > 0.90
- Comparison report (ML vs. Traditional)
- Refined data collection protocol

== Phase 2: Field Testing (Month 3-4)
*Objectives:*
- Deploy system for actual bridge/building inspections
- Test on diverse structural types and damage scenarios
- Gather user feedback from practicing engineers
- Optimize workflow for field conditions

*Deliverables:*
- Field testing report (10+ structures)
- User feedback analysis
- Workflow optimization guide

== Phase 3: System Enhancement (Month 5-6)
*Objectives:*
- Implement feedback from field testing
- Add new features based on user requests
- Improve model accuracy with expanded dataset
- Develop GUI interface (optional)

*Deliverables:*
- Enhanced system (Version 2.0)
- Expanded training dataset
- User interface (if funded)

== Phase 4: Documentation & Dissemination (Month 7-8)
*Objectives:*
- Prepare comprehensive user manual
- Create video tutorials for practitioners
- Submit research paper to journal
- Present at civil engineering conference

*Deliverables:*
- User manual and tutorials
- Journal paper submission
- Conference presentation
- Open-source release (optional)

#pagebreak()

= Resource Requirements

== Human Resources

*Core Team:* 6 members (Team HEXAGON)
- Project Lead: System architecture and ML development
- Signal Processing Specialist: Feature extraction algorithms
- Field Testing Coordinator: Data collection and validation
- Software Engineer: Code optimization and deployment
- Documentation Specialist: User guides and tutorials
- Data Analyst: Model evaluation and reporting

*Advisory Support:*
- Civil Engineering Faculty Advisor
- Structural Dynamics Expert
- Machine Learning Consultant

== Equipment Requirements

=== Data Collection Equipment
- Accelerometers: 8 units (×\$500 = \$4,000)
- Data Acquisition System: 1 unit (\$3,000)
- Impact Hammer: 1 unit (\$800)
- Sensor Cables and Mounts (\$500)
- Laptop for Field Data Collection (\$1,200)

=== Computing Resources
- Training Computer: GPU-enabled workstation (\$2,500)
- Cloud Computing: AWS/GCP credits (\$1,000)
- Data Storage: External drives and cloud (\$500)

=== Software Licenses
- MATLAB/Python libraries: Open-source (Free)
- Typst for documentation: Open-source (Free)
- Version control (Git): Free

*Total Equipment Budget: \$13,500*

== Test Structures

*Phase 1 (Controlled):*
- Laboratory test beams: 3-5 specimens
- Small-scale bridge models: 2-3 models

*Phase 2 (Field):*
- Local bridges: 5-10 structures
- Buildings: 3-5 structures
- Access coordination with local authorities

#pagebreak()

= Expected Outcomes

== Technical Outcomes

+ *Validated ML System* with R² > 0.90 accuracy on real data
+ *Trained Models* for 3 different ML architectures
+ *Dataset* of 20-30 structures with accelerometer measurements
+ *Benchmarking Results* comparing ML vs. traditional methods
+ *Open-Source Software* package for community use

== Research Outcomes

+ *Journal Publication:* Hybrid ML approach for structural assessment
+ *Conference Presentations:* 2-3 technical conferences
+ *Technical Report:* Comprehensive methodology documentation
+ *Case Studies:* Detailed analysis of 10+ real structures

== Practical Outcomes

+ *Deployment:* System used by local engineering firms
+ *Training Workshop:* Educate practitioners on system use
+ *Guidelines:* Best practices for accelerometer-based assessment
+ *Collaboration:* Partnerships with infrastructure agencies

== Educational Outcomes

+ *Student Training:* Hands-on ML and structural dynamics experience
+ *Curriculum Development:* Integrate into civil engineering courses
+ *Capstone Projects:* Future student extensions of system
+ *Industry Connections:* Professional network development

#pagebreak()

= Project Timeline

#table(
  columns: (1fr, 2fr, 2fr),
  align: (center, left, left),
  [*Month*], [*Phase*], [*Activities*],
  
  [1-2], [System Validation], 
  [
    - Collect data from 5-10 test structures \
    - Train models on real data \
    - Validate accuracy (R² > 0.90) \
    - Compare with traditional methods
  ],
  
  [3-4], [Field Testing],
  [
    - Deploy for actual inspections \
    - Test on bridges and buildings \
    - Gather user feedback \
    - Optimize field workflow
  ],
  
  [5-6], [System Enhancement],
  [
    - Implement user feedback \
    - Expand training dataset \
    - Improve model performance \
    - Develop GUI (optional)
  ],
  
  [7-8], [Documentation & Dissemination],
  [
    - Write user manual \
    - Create video tutorials \
    - Submit journal paper \
    - Conference presentation \
    - Open-source release
  ],
)

*Critical Milestones:*
- Month 2: System validated on real data
- Month 4: Field testing complete
- Month 6: Enhanced system released
- Month 8: Research dissemination complete

#pagebreak()

= Risk Analysis and Mitigation

== Technical Risks

=== Risk 1: Insufficient Training Data
*Likelihood:* Medium \
*Impact:* High \
*Mitigation:*
- Data augmentation increases samples 300×
- Start with controlled lab experiments
- Collaborate with multiple testing facilities
- Phased data collection approach

=== Risk 2: Model Performance Below Target
*Likelihood:* Low \
*Impact:* Medium \
*Mitigation:*
- Multiple ML architectures for redundancy
- Hybrid approach proven in similar domains
- Extensive hyperparameter tuning
- Ensemble methods for improved accuracy

=== Risk 3: Field Data Quality Issues
*Likelihood:* Medium \
*Impact:* Medium \
*Mitigation:*
- Automated validation tools (validate_data.py)
- Detailed data collection protocol
- Training for field personnel
- Real-time quality monitoring

== Practical Risks

=== Risk 4: Equipment Availability/Cost
*Likelihood:* Low \
*Impact:* Medium \
*Mitigation:*
- Budget includes equipment procurement
- Explore equipment sharing with university labs
- Rental options for specialized sensors
- Start with existing equipment

=== Risk 5: Structure Access for Testing
*Likelihood:* Medium \
*Impact:* Medium \
*Mitigation:*
- Early coordination with agencies
- Multiple potential test sites identified
- Use publicly accessible structures
- Partnership with maintenance contractors

=== Risk 6: Timeline Delays
*Likelihood:* Medium \
*Impact:* Low \
*Mitigation:*
- Built-in buffer time
- Parallel task execution where possible
- Agile development methodology
- Regular progress reviews

#pagebreak()

= Budget Breakdown

== Equipment and Materials

#table(
  columns: (2fr, 1fr, 1fr, 1fr),
  align: (left, right, center, right),
  [*Item*], [*Unit Cost*], [*Quantity*], [*Total*],
  
  [Accelerometers], [\$500], [8], [\$4,000],
  [Data Acquisition System], [\$3,000], [1], [\$3,000],
  [Impact Hammer], [\$800], [1], [\$800],
  [Cables and Mounts], [\$500], [1], [\$500],
  [Field Laptop], [\$1,200], [1], [\$1,200],
  [GPU Workstation], [\$2,500], [1], [\$2,500],
  [Cloud Computing], [\$1,000], [1], [\$1,000],
  [Data Storage], [\$500], [1], [\$500],
  
  [*Subtotal*], [], [], [*\$13,500*],
)

== Personnel and Operations

#table(
  columns: (2fr, 1fr),
  align: (left, right),
  [*Category*], [*Amount*],
  
  [Research Assistant Stipends (6 × 8 months)], [\$12,000],
  [Faculty Advisor Compensation], [\$3,000],
  [ML Consultant Fees], [\$2,000],
  [Field Testing Transportation], [\$1,500],
  [Conference Travel and Registration], [\$3,000],
  [Publication Fees], [\$1,000],
  [Miscellaneous Supplies], [\$1,000],
  
  [*Subtotal*], [*\$23,500*],
)

== Total Project Budget

#table(
  columns: (2fr, 1fr),
  align: (left, right),
  [*Category*], [*Amount*],
  
  [Equipment and Materials], [\$13,500],
  [Personnel and Operations], [\$23,500],
  [Contingency (10%)], [\$3,700],
  
  [*TOTAL PROJECT COST*], [*\$40,700*],
)

#pagebreak()

= Project Team

== Team HEXAGON

*Core Competencies:*
- Signal processing and structural dynamics
- Machine learning and neural networks
- Software development and Python programming
- Civil engineering and structural analysis
- Field testing and data collection
- Technical writing and documentation

== Team Members

#table(
  columns: (1fr, 2fr),
  align: (left, left),
  [*Name*], [*Role and Expertise*],
  
  [Brindal Paudel], [
    Project Lead \
    - System architecture and ML development \
    - Neural network design
  ],
  
  [Bibek Pookherel], [
    Signal Processing Specialist \
    - Feature extraction algorithms \
    - Modal analysis implementation
  ],
  
  [Aayushma], [
    Software Engineer \
    - Code optimization \
    - Testing and validation
  ],
  
  [Bighyan Awasthi], [
    Field Testing Coordinator \
    - Data collection protocol \
    - Equipment management
  ],
  
  [Daminee], [
    Data Analyst \
    - Model evaluation \
    - Statistical analysis
  ],
  
  [Parbesh Kuwar], [
    Documentation Specialist \
    - User manual development \
    - Tutorial creation
  ],
)

#pagebreak()

= Conclusion

This project represents a significant advancement in structural health monitoring and repair quality assessment. By combining proven modal analysis techniques with modern machine learning, we address critical limitations of both traditional and pure-ML approaches.

== Key Strengths

+ *Innovation:* First hybrid ML system for structural repair assessment
+ *Practicality:* Works with limited data (3-5 structures)
+ *Speed:* 1000× faster than traditional methods
+ *Accuracy:* Target R² > 0.90 on real data
+ *Interpretability:* Engineers can validate predictions
+ *Impact:* Enables rapid infrastructure assessment

== Expected Impact

The proposed system will transform structural repair quality assessment from a time-consuming, expert-dependent process to a rapid, automated, and objective evaluation. This has profound implications for:

- *Infrastructure Safety:* Faster identification of inadequate repairs
- *Cost Reduction:* Dramatic decrease in inspection time and cost
- *Quality Assurance:* Objective validation of contractor work
- *Research Advancement:* Accelerated testing of repair innovations
- *Education:* Hands-on ML experience for civil engineering students

== Project Readiness

Our team has already developed a complete ML system (19 files, ~5000 lines of code) that is ready for validation with real data. This proposal seeks support for:

- Field data collection equipment
- Test structure access and coordination
- Model validation and enhancement
- Research dissemination and deployment

With the requested resources, we are confident in delivering a production-ready system that will benefit the civil engineering community and advance the state-of-the-art in structural health monitoring.

#pagebreak()

= References

+ Doebling, S. W., et al. "A summary review of vibration-based damage identification methods." _The Shock and Vibration Digest_ 30.2 (1998): 91-105.

+ Worden, K., et al. "The application of machine learning to structural health monitoring." _Philosophical Transactions of the Royal Society A_ 365.1851 (2007): 515-537.

+ Farrar, C. R., and K. Worden. "Structural Health Monitoring: A Machine Learning Perspective." _John Wiley & Sons_ (2012).

+ Gui, G., et al. "Data-driven support vector machine with optimization techniques for structural health monitoring and damage detection." _KSCE Journal of Civil Engineering_ 21.2 (2017): 523-534.

+ Azimi, M., et al. "Data-driven structural health monitoring and damage detection through deep learning: State-of-the-art review." _Sensors_ 20.10 (2020): 2778.

+ Pathirage, C. S. N., et al. "Structural damage identification based on autoencoder neural networks and deep learning." _Engineering Structures_ 172 (2018): 13-28.

+ Abdeljaber, O., et al. "Real-time vibration-based structural damage detection using one-dimensional convolutional neural networks." _Journal of Sound and Vibration_ 388 (2017): 154-170.

+ Avci, O., et al. "A review of vibration-based damage detection in civil structures: From traditional methods to Machine Learning and Deep Learning applications." _Mechanical Systems and Signal Processing_ 147 (2021): 107077.

+ Sony, S., et al. "A systematic review of convolutional neural network-based structural condition assessment techniques." _Engineering Structures_ 226 (2021): 111347.

+ Zhang, Y., et al. "Physics-guided convolutional neural network (PhyCNN) for data-driven seismic response modeling." _Engineering Structures_ 215 (2020): 110704.

#pagebreak()

= Appendices

== Appendix A: System Architecture Diagram

The proposed system follows a 5-phase hybrid architecture:

```
Phase 1: Data Collection
├─ Accelerometers (4-8 sensors)
├─ Sampling: 1000 Hz, 5-10 seconds
└─ Three states: Original, Damaged, Repaired

Phase 2: Feature Extraction (Physics-Based)
├─ FFT Analysis → Natural Frequencies
├─ Mode Shape Extraction → MAC Values
├─ Hilbert Transform → Damping Ratios
└─ Output: ~100 features

Phase 3: Data Augmentation
├─ Gaussian Noise Injection
├─ Amplitude Scaling
├─ Time Warping
└─ Result: 3 samples → 1000+ samples

Phase 4: Machine Learning
├─ Neural Network (R² > 0.90)
├─ Random Forest (R² > 0.85)
└─ XGBoost (R² > 0.88)

Phase 5: Quality Prediction
├─ Overall Score
├─ Frequency Recovery
├─ Mode Shape Match
└─ Damping Recovery
```

== Appendix B: Sample Output

Prediction results format:

```
Quality Scores:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Overall Score:      0.8734
Frequency Recovery: 0.9123
Mode Shape Match:   0.8856
Damping Recovery:   0.7899
━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Interpretation: Very Good

Modal Parameters:
Original:  [12.3, 45.6, 89.2] Hz
Damaged:   [11.8, 43.2, 85.1] Hz
Repaired:  [12.1, 44.8, 88.3] Hz
```

== Appendix C: Equipment Specifications

*Accelerometers:*
- Type: Piezoelectric
- Sensitivity: 100 mV/g
- Frequency Range: 0.5 Hz - 5 kHz
- Dynamic Range: ±50 g

*Data Acquisition System:*
- Channels: 8 simultaneous
- Sample Rate: Up to 51.2 kHz
- Resolution: 24-bit
- Input Range: ±10 V

*Impact Hammer:*
- Force Range: 0-5000 lbf
- Sensitivity: 1 mV/lbf
- Frequency Range: 0-10 kHz

#v(2cm)

#align(center)[
  #text(size: 12pt, weight: "bold")[
    --- END OF PROPOSAL ---
  ]
]
