# eScooter-Heartbeat-Sensor-Fusion

## Beschreibung
Mit diesem Repository lassen sich aus Messdaten, die auf dem E-Scooter aufgenommen wurden, mittels STAPLE eine Ground Truth erstellen.
Damit können dann neuronale Netze trainiert und getestet werden. Außerdem lässt sich eine konkrete Herzschlagerkennung auf den Messdaten ausführen.

## Installation
Python version verwendet: 3.10.9

Conda Packages installed:  
  - tensorflow-gpu
  - scikit-learn
  - matplotlib
  - openpyxl
  - pandas 

## Benutzung
Wichtige Dateien:
  - Start_STPLE_ecg.m + libs (Folder):
      STAPLE Algortithmus in Matlab

  - npy_writer.py
      Convertiert die aufgenommenen Signale und durch STAPLE erkannte R-Peaks in für das Preprocessing benötigte Format.

  - preprocessing.py + configs_prep*.py
      Verarbeitet die convertierten Daten zu Training und Test Sets für das Training.

  - loo.py + configs*.py
      Sorgt für das Training aller Netze. In den configs*.py können verschiedene Parameter gesetzt werden.

  - gen_train_eval_model.py
      Führt das Training für ein Netz aus (wird durch loo.py viele Male ausgeführt).

  - tester_loo.py
      Testet die trainierten Netze mit den Test Sets und schreibt alles in viele Excel-Tabellen.

  - fazit_all_test.py
      Fasst alle Excel-Tabellen vom Testen zusammen.

  - heartbeat_combined.py
      Führt die konkrete Herzschlagerkennung auf den aufgenommenen Signalen aus und gibt Excel-Tabelle mit Ergebnissen aus.

  - config_heartbeat.py
      Hier werden Pfade und andere Parameter für heartbeat_combined.py festgelegt.

  - utils.py
      Hier sind Funktionen enthalten, die von anderen Skripten verwendet werden.

  - cnn_functions.py
      Hier sind Funktionen enthalten, die von anderen Skripten verwendet werden.

  - combinations.py
      Hier sind Funktionen enthalten, die von anderen Skripten verwendet werden.

  - run_all_gpu.job
      Dieses Bash-Skript führt alles der Reihe nach aus. Halten Sie sich an dieses Skript und seine Kommentare!


-> run_all_gpu.job ist die Anleitung als bash-Skript

## Dateistruktur
out/: Enthält alle trainierten Netze + Excel-Auswertungen + pickled Testergebnisse zur Visualisierung

src/: Enthält alle Skripte fürs Preprocessing, Training, Testing und Auswertungen

   - src/bin/: Enthält alle Skripte fürs Training, Testing und Auswertungen

   - src/model/: Enthält Modellbeschreibungen

   - src/preprocessing/: Enthält alle Skripte fürs Preprocessing

## Skript für die Aufnahme
Der Python-Code zur Aufnahme einer Messung befindet sich im Ordner recording Skript. Mit den StartFile*.sh können Messaufnahmen bequem vom Raspberry Pi aus gestartet werden. Der Code sollte sich aber bereits auch auf dem Raspberry Pi befinden.

   - StartFile_acc.sh: Startet eine 15-minütige Messung mit Videoaufzeichnung

   - StartFile_IR.sh: Startet eine 2-minütige Messung ohne Videoaufzeichnung

   - Aufnahme_Alex_acc/plot_ecg_acc.py: Mit diesem Skript können die aufgenommenen Daten testweise dargestellt werden.


## Tipps und Tricks:
- Wählen Sie für die Training Sets einen Speicherort mit VIEL Speicher, denn diese Daten können groß werden.
