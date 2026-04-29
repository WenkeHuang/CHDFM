# Diagnostic and Interpretive Gains in First Trimester Congenital Heart Disease via Foundation Models

> Wenke Huang<sup>1,2</sup>, Wenjia Lei<sup>3</sup>, ..., Mang Ye<sup>1</sup>, Qingqing Wu<sup>3</sup>, Bo Du<sup>1</sup>, Dacheng Tao<sup>2</sup>

> *Manuscript, 2026*

> Project Page: [https://wenkehuang.github.io/CHDFM](https://wenkehuang.github.io/CHDFM)

<sup>1</sup> School of Computer Science, Wuhan University, Wuhan, China

<sup>2</sup> College of Computing and Data Science, Nanyang Technological University, Singapore

<sup>3</sup> Department of Ultrasound, Beijing Obstetrics and Gynecology Hospital, Capital Medical University. Beijing Maternal and Child Health Care Hospital, Beijing, China

## Abstract

Effective first-trimester screening for congenital heart disease (CHD) remains an unmet clinical need, and automated analysis is critical for clinical decision-making. Despite recent advances of foundation models in clinical workflows, the ability to analyze CHD remains limited, primarily due to the lack of CHD-oriented reasoning annotation. This paper aims to bridge this gap. Specifically, we collect a large cohort of first-trimester cardiac screenings across multiple regions in China, comprising 10,821 image-pathology pairs with clinical imaging phenotypes. Based on this cohort, we develop **CHD-FM**, a versatile foundation model tailored for first-trimester CHD analysis. Through a multi-stage training paradigm, including **visual domain adaptation** and **clinical phenotypes reinforcement**, CHD-FM systematically acquires disease diagnosis knowledge and reasoning interpretive capabilities for the CHD scope. In rigorous evaluations, CHD-FM consistently outperformed state-of-the-art commercial and open-source foundation models, and matched or surpassed experienced clinicians across retrospective, prospective, and external cohorts. Collectively, CHD-FM significantly advances the development of more reliable and clinically relevant CHD analysis.

## Overview

![CHD-FM Overview](./assets/CHD_FM_Overview.jpg)

## Code Release

This repository provides a clean, data-free implementation of CHD-FM for research use. It contains the core code for visual domain adaptation, clinical phenotype-guided reinforcement learning, prompt templates, reward functions, and evaluation utilities.

To protect patient privacy, this public release does not include fetal ultrasound images, patient tables, annotations, trained checkpoints, generated predictions, commercial API outputs, logs, or doctor-scoring results.
