# Validation report

Generated 2026-11-05 10:36

**0 errors · 19 warnings · 40 info**

- **ERROR** — fix before analysis
- **WARN** — decide / ask your prof
- **INFO** — for your notes

## Needs attention

- **WARN** · *16S ASV table — ASV table.xlsx* — 11 samples below 5,000 reads: 101-NB (3418), 108-NB (4402), 105-NB (2395), 129-2B (1438), 135-3A (4493), 135-3B (3868), 135-3C (4314), 135-3D (3515) … (+3 more)
- **WARN** · *Taxonomy — Taxonomy_Silva_ASV.xlsx* — 8479 confidence values were Excel-mangled (e.g. '9,297,065,288,170,910') and repaired. Better: re-export taxonomy.tsv straight from QIIME2, never open it in Excel.
- **WARN** · *16S metadata — Metadata_Multiomics_16S.xlsx* — 152 16S dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- **WARN** · *16S metadata — Metadata_Multiomics_16S.xlsx* — 10 metadata samples have no sequencing data: 127-1, 127-2, 128-1, 128-2, 129-1A, 129-1B, 129-2A, 135-1A … (+2 more)
- **WARN** · *Lipid — MA_JD_255_LC_MS_Lipid.xlsx* — 60 lipid dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- **WARN** · *Lipid — MA_JD_255_LC_MS_Lipid.xlsx* — 'PC 36:4' appears twice with DIFFERENT values — kept both as 'PC 36:4' and 'PC 36:4 [2]'. Ask which is right (different adduct/retention time?)
- **WARN** · *Lipid — MA-JD-255_IBDLipidomics Data Matrix.xlsx::MA-JD-255_IBD Dog Faecal Lipido* — 60 lipid dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- **WARN** · *Lipid — MA-JD-255_IBDLipidomics Data Matrix.xlsx::MA-JD-255_IBD Dog Faecal Lipido* — 'PC 36:4' appears twice with DIFFERENT values — kept both as 'PC 36:4' and 'PC 36:4 [2]'. Ask which is right (different adduct/retention time?)
- **WARN** · *Lipid — MA-JD-255_IBDLipidomics Data Matrix.xlsx::MA-JD-255_IBD Dog Faecal Lipido* — 3 standards vary >30% CV across samples (injection/extraction drift?): PG 17:0 17:0 (IS) (41%), TG-D5 (IS) (38%), PE-D31(IS) (33%)
- **WARN** · *Polar — MA_JD_255_LC_MS_Polar.xlsx* — 60 polar dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- **WARN** · *Polar — MA_JD_255_LC_MS_Polar.xlsx* — 19 'STD…*' columns kept as metabolites (assumed: identified against a standard mix). Confirm with whoever ran the LC-MS: STD1* Deoxyuridine, STD1* D-Glucurono-6,3-lactone, STD1* D-Maltose … (+16 more)
- **WARN** · *Polar — MA_JD_255_LC_MS_Polar.xlsx* — 5 compounds measured in more than one panel (pick one or average): Galacturonic acid x3, myo-Inositol x2, Oxoglutaric acid x2, Dodecanoic acid x2, 5-Hydroxylysine x2
- **WARN** · *Polar — MA_JD_255_LC_MS_Polar.xlsx* — 2 features missing in >50% of samples: 02* N-Acetylhistamine, 04* Uridine diphosphate-N-acetylglucosamine
- **WARN** · *Polar — MA-JD-255_LCMS_Polar_Data Matrix.xlsx::MH-Pro_combined* — 60 polar dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- **WARN** · *Polar — MA-JD-255_LCMS_Polar_Data Matrix.xlsx::MH-Pro_combined* — 19 'STD…*' columns kept as metabolites (assumed: identified against a standard mix). Confirm with whoever ran the LC-MS: STD1* Deoxyuridine, STD1* D-Glucurono-6,3-lactone, STD1* D-Maltose … (+16 more)
- **WARN** · *Polar — MA-JD-255_LCMS_Polar_Data Matrix.xlsx::MH-Pro_combined* — 5 compounds measured in more than one panel (pick one or average): Galacturonic acid x3, myo-Inositol x2, Oxoglutaric acid x2, Dodecanoic acid x2, 5-Hydroxylysine x2
- **WARN** · *Polar — MA-JD-255_LCMS_Polar_Data Matrix.xlsx::MH-Pro_combined* — 2 features missing in >50% of samples: 02* N-Acetylhistamine, 04* Uridine diphosphate-N-acetylglucosamine
- **WARN** · *Linking datasets on Dog + Visit* — 1 Dog+Visit rows where collection dates disagree by >3 days — is 'Visit' the same thing in both datasets? D12-V2 (50d)
- **WARN** · *Linking datasets on Dog + Visit* — Stage disagrees in 1 rows: D12-V2

## Full log

### 16S ASV table — ASV table.xlsx
- `INFO` skipped 1 line(s) above the header (e.g. '# Constructed from biom file')
- `INFO` 8480 ASVs x 190 samples; depth median 27,965 (min 929, max 90,128)
- `WARN` 11 samples below 5,000 reads: 101-NB (3418), 108-NB (4402), 105-NB (2395), 129-2B (1438), 135-3A (4493), 135-3B (3868), 135-3C (4314), 135-3D (3515) … (+3 more)
- `INFO` 5235 ASVs occur in only one sample

### Taxonomy — Taxonomy_Silva_ASV.xlsx
- `WARN` 8479 confidence values were Excel-mangled (e.g. '9,297,065,288,170,910') and repaired. Better: re-export taxonomy.tsv straight from QIIME2, never open it in Excel.
- `INFO` confidence range 0.700–1.000
- `INFO` 8480 ASVs; 16% have no genus-level assignment
- `INFO` dysbiosis-index genus 'Peptacetobacter' not found (check SILVA spelling)

### 16S metadata — Metadata_Multiomics_16S.xlsx
- `WARN` 152 16S dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- `INFO` stage values: {'Active': 123, 'nan': 53, 'Remission': 24}
- `INFO` type_ce values: {'FRE': 77, 'nan': 48, 'FMT': 46, 'IRE': 24, 'Donor': 5}
- `INFO` pre_post_tx values: {'Pre_treatment': 89, 'nan': 87, 'Post_treatment': 24}
- `INFO` sample types: Faeces 81, Duodenum_Biopsy 40, Cytology_Brush 24, Positive_control 24, Negative_control 24, Faeces_Donor 5, Ileum_Biopsy 2
- `INFO` 27 '-NB' samples = same sample sequenced WITHOUT blocking primer (kept, not linked)
- `INFO` 78 faecal samples (blocking primer) will be linked to metabolomics. Tissue, brush, donor and control samples stay in samples_16s.csv for their own analyses.
- `INFO` 48 sequencing/extraction controls (24 negative). Read depth median: negative controls 4403.5, faeces 31001.0
- `WARN` 10 metadata samples have no sequencing data: 127-1, 127-2, 128-1, 128-2, 129-1A, 129-1B, 129-2A, 135-1A … (+2 more)

### Sample weights — MA-JD-255_LCMS_Polar_Data Matrix.xlsx::Samples Info
- `INFO` 60 samples; faecal dry-matter fraction 0.04–0.57 (median 0.31)

### Lipid — MA_JD_255_LC_MS_Lipid.xlsx
- `WARN` 60 lipid dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- `INFO` 60 samples; weight range 1.1895247332686711–14.273520964962666; stage values {'Active': 38, 'Remission': 22}
- `WARN` 'PC 36:4' appears twice with DIFFERENT values — kept both as 'PC 36:4' and 'PC 36:4 [2]'. Ask which is right (different adduct/retention time?)
- `INFO` lipid classes: PC 57, PE 48, TG 47, Cer 31, LPC 30, DG 20, SM 18, CE 15, AcylCarnitine 12, LPE 9, PI 6, Hex1Cer 6, Hex2Cer 6, dhCer 5, PG 4, Sulfatide 4, Hex3Cer 3, GM3 3, PS 2, oxCE 2, COH 1, Ubiquinone 1
- `INFO` 330 measured features, 0 internal standards/spikes set aside
- `INFO` overall missing 0.0%; zeros 0.0%

### Lipid — MA-JD-255_IBDLipidomics Data Matrix.xlsx::MA-JD-255_IBD Dog Faecal Lipido
- `INFO` 15 QC/blank/pool rows set aside (not samples): PBQC_001, PBQC_002, PBQC_003, PBQC_004, PBQC_005, PBQC_006, PBQC_007, PBQC_008 … (+7 more)
- `WARN` 60 lipid dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- `INFO` 60 samples; weight range 21.8–29.4; stage values {'0': 38, '1': 22}
- `WARN` 'PC 36:4' appears twice with DIFFERENT values — kept both as 'PC 36:4' and 'PC 36:4 [2]'. Ask which is right (different adduct/retention time?)
- `INFO` lipid classes: PC 57, PE 48, TG 47, Cer 31, LPC 30, DG 20, SM 18, CE 15, AcylCarnitine 12, LPE 9, PI 6, Hex1Cer 6, Hex2Cer 6, dhCer 5, PG 4, Sulfatide 4, Hex3Cer 3, GM3 3, PS 2, oxCE 2, COH 1, Ubiquinone 1
- `INFO` 330 measured features, 4 internal standards/spikes set aside
- `WARN` 3 standards vary >30% CV across samples (injection/extraction drift?): PG 17:0 17:0 (IS) (41%), TG-D5 (IS) (38%), PE-D31(IS) (33%)
- `INFO` overall missing 0.0%; zeros 0.0%

### Lipid — comparing file versions
- `INFO` primary file = MA_JD_255_LC_MS_Lipid.xlsx (first in CONFIG)
- `INFO` MA-JD-255_IBDLipidomics Data Matrix.xlsx::MA-JD-255_IBD Dog Faecal Lipido vs primary: same data. all shared feature values identical; weights differ — primary = dry-matter weight (wet x mg_dry/mg_wet), other = wet weight; stage coded differently but consistently: 0=Active, 1=Remission
- `INFO` primary has no internal standards; using the 4 from MA-JD-255_IBDLipidomics Data Matrix.xlsx::MA-JD-255_IBD Dog Faecal Lipido for QC

### Polar — MA_JD_255_LC_MS_Polar.xlsx
- `INFO` 14 QC/blank/pool rows set aside (not samples): nan, nan, nan, nan, nan, nan, nan, nan … (+6 more)
- `WARN` 60 polar dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- `INFO` 60 samples; weight range 0.8880698351115421–12.324526134405515; stage values {'Active': 38, 'Remission': 22}
- `WARN` 19 'STD…*' columns kept as metabolites (assumed: identified against a standard mix). Confirm with whoever ran the LC-MS: STD1* Deoxyuridine, STD1* D-Glucurono-6,3-lactone, STD1* D-Maltose … (+16 more)
- `WARN` 5 compounds measured in more than one panel (pick one or average): Galacturonic acid x3, myo-Inositol x2, Oxoglutaric acid x2, Dodecanoic acid x2, 5-Hydroxylysine x2
- `INFO` 276 measured features, 3 internal standards/spikes set aside
- `INFO` overall missing 2.4%; zeros 0.0%
- `WARN` 2 features missing in >50% of samples: 02* N-Acetylhistamine, 04* Uridine diphosphate-N-acetylglucosamine

### Polar — MA-JD-255_LCMS_Polar_Data Matrix.xlsx::MH-Pro_combined
- `INFO` 14 QC/blank/pool rows set aside (not samples): JD_PBQC_001, JD_PBQC_002, JD_PBQC_003, JD_PBQC_004, JD_PBQC_005, JD_PBQC_006, JD_PBQC_007, JD_PBQC_008 … (+6 more)
- `WARN` 60 polar dates were already Excel dates — Excel may have guessed day/month order. Spot-check a few against the lab sheet.
- `INFO` 60 samples; weight range 20.9–29.8; stage values {'Active': 38, 'Remission': 22}
- `WARN` 19 'STD…*' columns kept as metabolites (assumed: identified against a standard mix). Confirm with whoever ran the LC-MS: STD1* Deoxyuridine, STD1* D-Glucurono-6,3-lactone, STD1* D-Maltose … (+16 more)
- `WARN` 5 compounds measured in more than one panel (pick one or average): Galacturonic acid x3, myo-Inositol x2, Oxoglutaric acid x2, Dodecanoic acid x2, 5-Hydroxylysine x2
- `INFO` 276 measured features, 3 internal standards/spikes set aside
- `INFO` overall missing 2.4%; zeros 0.0%
- `WARN` 2 features missing in >50% of samples: 02* N-Acetylhistamine, 04* Uridine diphosphate-N-acetylglucosamine

### Polar — comparing file versions
- `INFO` primary file = MA_JD_255_LC_MS_Polar.xlsx (first in CONFIG)
- `INFO` MA-JD-255_LCMS_Polar_Data Matrix.xlsx::MH-Pro_combined vs primary: same data. all shared feature values identical; weights differ — primary = dry-matter weight (wet x mg_dry/mg_wet), other = wet weight

### Linking datasets on Dog + Visit
- `WARN` 1 Dog+Visit rows where collection dates disagree by >3 days — is 'Visit' the same thing in both datasets? D12-V2 (50d)
- `WARN` Stage disagrees in 1 rows: D12-V2
- `INFO` Type_CE code in lipid file vs 16S letters: 0→FRE, 1→FMT, 2→IRE  (confirm this mapping with your prof)
- `INFO` Type_CE code in polar file vs 16S letters: 0→FRE, 1→FMT, 2→IRE  (confirm this mapping with your prof)
- `INFO` Dog+Visit coverage: 16s+lipid+polar: 60, 16s: 18
- `INFO` 60 Dog+Visit samples have ALL of 16s, lipid, polar (these are your integration samples)
