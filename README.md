# Spec2VecWithML

Machine Learning Project, mixing old repositories in one projects: 
  * `specSimulator` : capable to create simulate pairs of Spectrum / Spectrogram for multiple observatory and multiple parameters
    * *Old repository* : https://github.com/AngeloLF/SpecSimulator
  * `models` : containt some ML models (CNNs, ViTs, AE ...) to predict a spectrum from a spectrogram
    * *Old repository* : https://github.com/AngeloLF/Spec2vecModels
  * `applies` : for apply ML models (and Spectractor)
    * *Old repository* : https://github.com/AngeloLF/Spec2vecAnalyse
  * `analyses` : for analyse ML models (and Spectractor)
    * *Old repository* : https://github.com/AngeloLF/Spec2vecAnalyse
  * `extractAtmos` : for extract atmosphere parameters from predicted spectrum by ML models (and Spectractor)
    * *Old repository* : https://github.com/AngeloLF/ExtractAtmos
  * `jobsAndBots` : for create batch with ccin2p3 and create bot (Telegram and Discord)
    * *Old repository* : https://github.com/AngeloLF/TeleBot_Perso

This repo containt also a folder **Spectractor**. It's a modified version of original algo here :
 * https://github.com/LSSTDESC/Spectractor




## Using `making_batch.py` to create batch (at CCIN2P3 or local)

Full pipeline, for create and train few models and compare to Spectractor.

Option :
  * Add argv *local* to create a local batch
  * Add argv *nomult* to create only one batch


### Simulation of datasets :

For create *train*, *valid* and some *test*.
Need arguments:
  * `nsimu` : the size of each dataset
  * `type` : the type of each dataset, like :
    * *train* : train dataset 
    * *valid* : valid dataset
    * *test* : test dataset
    * *testot* : test "other targets", with unknow target in train
    * *testext* : test "extension", with a wide range of parameters
    * *testgauss* : test with gaussian 2D PSF
    * *testna* : test with 2 moffats PSF, with one not aligned
    * *testgaussna* : test with 2 gaussians 2D PSF, with one not aligned
    * *teststardice* : test with the extracted PSF of StarDice using MonoDice
  * `tel` : telescope. Can be give individualy or once for all. Tel available :
    * *ctio* : Cerro Tololo Inter-American Observatory, Chili
    * *stardice* : A 40 cm telescope in OHP, France
    * *auxtel* : The auxialiary telescope of Rubin Observatoire, Chili
  * `seed` : seed to pick parameters

```bash
python jobAndBots/making_batch.py simu nsimu=16384,2048,1024,1024,1024 type=train,valid,test,testext,testot seed=413 tel=auxtel
```


### Training models

For training models :
  * `model` : list of model architecture (like *SCaM*, *SotSu*, ...)
  * `loss` : loss function (like *chi2*, *MSE*, ...)
  * `train` : name of trains, but only the number of simulations (like *16k* for "train16kauxtel")
  * `lr` : list of learning rates (like *1e-4*, *1e-5*, ...)
  * `tel` : list of telescope (like *auxtel*, *ctio*, *stardice*, ...)
  * `seed` : seed

```bash
python jobAndBots/making_batch.py training model=SCaM loss=chi2,MSE train=16k lr=1e-4,1e-5 tel=auxtel e=500 seed=413
python jobAndBots/making_batch.py training model=FOPASS loss=MSEn train=16k lr=1e-4,1e-5 tel=auxtel e=500 seed=413
```


### Apply models

For apply a model, and also apply Spectractor :
  * `model` : list of model architecture (like *SCaM*, *SotSu*, ...)
  * `loss` : loss function (like *chi2*, *MSE*, ...)
  * `train` : name of trains, but only the number of simulations (like *16k* for "train16kauxtel")
  * `lr` : list of learning rates (like *1e-4*, *1e-5*, ...)
  * `tel` : list of telescope (like *auxtel*, *ctio*, *stardice*, ...)
  * `test` : list of test to apply, like :
    * *x* : for classic test
    * *ext* : for testEXT
    * *ot* : for testOT
    * *gaussian* for testGAUSSIAN
    * *gaussianna* : for testGAUSSIANNA
    * *stardice* for testSTARDICE
  * `seed` : seed

For apply Spectractor, *test* and *tel* needed. *ncpu* can also be given, to cut the apply.

```bash
python jobAndBots/making_batch.py apply model=SCaM loss=chi2,MSE train=16k lr=1e-4,1e-5 tel=auxtel test=x,ext,ot seed=413
python jobAndBots/making_batch.py apply model=FOPASS loss=MSEn train=16k lr=1e-4,1e-5 tel=auxtel test=x,ext,ot seed=413
python jobAndBots/making_batch.py apply_spectractor test=x,ext,ot tel=auxtel ncpu=100 seed=413
```


### Analyse spectrum from apply

For analyse results :
  * `model` : list of model architecture (like *SCaM*, *SotSu*, ...)
  * `loss` : loss function (like *chi2*, *MSE*, ...)
  * `train` : name of trains, but only the number of simulations (like *16k* for "train16kauxtel")
  * `lr` : list of learning rates (like *1e-4*, *1e-5*, ...)
  * `tel` : list of telescope (like *auxtel*, *ctio*, *stardice*, ...)
  * `test` : list of test to apply (like *x*, *ot*, ...)
  * `score` : list of score to calculate (like *L1*, *chi2*, ...)
  * `seed` : seed


```bash
python jobAndBots/making_batch.py analyse model=SCaM loss=chi2,MSE lr=1e-4,1e-5 train=16k test=x,ext,ot tel=auxtel score=L1,chi2 seed=413
python jobAndBots/making_batch.py analyse model=Spectractor loss=x lr=0e+0 train=x test=x,ext,ot tel=auxtel score=L1,chi2 seed=413
```


### Produce resume analyse

All analyses can be resume in single html pages with all scores, and additionnal graphs. Need to give `seed` for spectractor scores in `specseed` argv. Just make :

```bash
python analyses/recup_score.py specseed=413
```


### Atmo extraction

Extraction of atmo. params. from prediction spectrum, using SpectrumFitWorkspace and run_spectrum_minimisation from spectractor.fit.fit_spectrum.

For extract :
  * `model` : list of model architecture (like *SCaM*, *SotSu*, ...)
    * *Spectractor* for Spectractor spectrum (like *Apply*)
    * *spectractorfile* for atmos extractions with Spectractor files
    * *true* for atmos extractions in simulated spectrum
  * `loss` : loss function (like *chi2*, *MSE*, ...)
  * `train` : name of trains, but only the number of simulations (like *16k* for "train16kauxtel")
  * `lr` : list of learning rates (like *1e-4*, *1e-5*)
  * `tel` : list of telescope (like *auxtel*, *ctio*, *stardice*, ...)
  * `test` : list of test to apply (like *x*, *ot*, ...)
  * `seed` : seed

```bash
python jobAndBots/making_batch.py extract_atmo model=SCaM loss=chi2,MSE lr=1e-4,1e-5 train=16k test=x,ext,ot tel=auxtel seed=413 ncpu=20
python jobAndBots/making_batch.py extract_atmo model=FOPASS loss=MSEn lr=1e-4,1e-5 train=16k test=x,ext,ot tel=auxtel seed=413
python jobAndBots/making_batch.py extract_atmo model=Spectractor,spectractorfile,true loss=x lr=0e+00 train=x test=x tel=auxtel seed=413 ncpu=20
```


### Atmo analyse

Analyse of atmo extraction, for a test folder. Make plots and HTML in `./results/analyse/extractAtmos/<test_folder>`

For analyse:
  * `test` : list of test to apply (like *x*, *ot*, ...)
  * `tel` : list of telescope (like *auxtel*, *ctio*, *stardice*, ...)
  * `seed` : seed

```bash
python jobAndBots/making_batch.py analyse_atmo test=x tel=auxtel seed=413
```









