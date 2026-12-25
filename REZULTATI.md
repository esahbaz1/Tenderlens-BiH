# TenderLens BiH: rezultati

> Brojevi su iz izvršenog Colab pokretanja cijelog postupka i odgovaraju projektnoj dokumentaciji.

## Sažetak (AUROC na sintetičkim anomalijama)

A = uvećane vrijednosti, B = tri kolone na ekstremu, C = dodjela veća od procjene, D = zamijenjen naziv,
E = zamijenjen dobavljač. Konk. = konkurentni postupci, DS = direktni sporazumi.

| Model | A | B | C | D | E | prosjek |
|---|---|---|---|---|---|---|
| Konk.: Isolation Forest (tabela) | 0,576 | 0,872 | 0,492 | 0,508 | 0,488 | |
| Konk.: autoencoder (tabela) | 0,678 | 0,993 | 0,927 | 0,507 | 0,492 | 0,719 |
| Konk.: ansambl, zbir | 0,625 | 0,963 | 0,810 | 0,742 | 0,756 | 0,779 |
| Konk.: ansambl, maksimum | 0,558 | 0,969 | 0,783 | 0,722 | 0,760 | 0,758 |
| DS: autoencoder (tabela) | 0,764 | 0,850 | | 0,508 | 0,505 | 0,656 |
| DS: ansambl, zbir | 0,694 | 0,802 | | 0,677 | 0,777 | 0,737 |
| DS: ansambl, maksimum | 0,684 | 0,819 | | 0,663 | 0,783 | 0,737 |

Ansambl u ovoj tabeli rangira dobavljača posebno za poznate i nepoznate. Stvarna lista (`s40`, `s64`) dijeli
dobavljače po popularnosti (0, 1, 2–4, 5–19, 20+ naručilaca); ta varijanta ima prosjek 0,773 (zbir) i
0,752 (maksimum) za konkurentne.

Označeno je 1.287 postupaka: 457 konkurentnih (od 45.662) i 830 direktnih sporazuma (od 50.000).
Glavni izvor: tabela 537, tekst 402, dobavljač 348.

## Ručni pregled

Prema dokumentaciji tima, ručno su pregledane 84 procedure: procjena se sa sistemom slagala u 78 (92,86%),
a nije u 6. To je udio slaganja na tom uzorku, a ne preciznost sistema na svim nabavkama. Pojedinačne ocjene
i kriteriji nisu u repozitoriju. Faze `s90` i `s91` prave uzorak za slijepi pregled i računaju udio neobičnih
među označenim i slučajnim postupcima (Fisherov test); te mjere ovdje nisu prijavljene.

## Detaljni nalazi

**Vlastiti model.** TenderFuse je jedan transformer s tokenima tabele, teksta, naručioca i dobavljača, treniran
samonadzirano (rekonstrukcija maskiranih feature-a + kontrastivno predviđanje maskiranog teksta/dobavljača iz ostatka).
- Zamijenjen naziv (D) i zamijenjen dobavljač (E) tabelarni modeli ne mogu otkriti (AUROC ≈ 0,5). Komponenta teksta ima
  AUROC 0,80 (konkurentni) i 0,74 (DirectAgreement), komponenta dobavljača 0,70 i 0,83.
- Tekst se bolje predviđa uz graf (0,62 → 0,80 konkurentni; 0,56 → 0,74 DirectAgreement): modaliteti se međusobno pojačavaju.
- Autoencoder ostaje najbolji na tabelarnim anomalijama (C: 0,93). Ansambl (AE + tekst + dobavljač) je najrobusniji
  kroz sve vrste anomalija: prosječni AUROC 0,78 prema 0,72 (konkurentni) i 0,74 prema 0,66 (DirectAgreement).
- Stabilnost kroz seed-ove: faza `s24` (`seed_results_v1.json`).

**Kontrola s jednostavnim baseline-ima.** Odgovara na pitanje donosi li TenderFuse nešto što ne donosi jednostavno spajanje istih modaliteta.
- *Tekst:* komponenta teksta TenderFuse-a bolja je od udaljenosti naziva od centroida ranijih naziva istog naručioca: AUROC 0,80 prema 0,67 (konkurentni) i 0,74 prema 0,64 (DirectAgreement). Ovo je pravi doprinos dubokog modela.
- *Dobavljač:* komponenta dobavljača nije bolja od običnog brojanja ranijih ugovora para (0,70 prema 0,71; DirectAgreement 0,83 prema 0,86). Detekcija zamijenjenog dobavljača objašnjava se novošću para, a taj test je i konstruisan tako da je brojanje otkriva.
- *Ansambl:* TenderFuse-ansambl je u prosjeku bolji od jednostavnog ansambla za 0,04 AUROC (konkurentni) i 0,03 (DirectAgreement) (D +0,13 i +0,08; E +0,07 i +0,03, redom konkurentni i DirectAgreement; na tabelarnim tipovima razlika uglavnom oko nule) i za 0,13 od autoencodera nad običnom konkatenacijom svih modaliteta, koja kvari tabelarnu detekciju (C: 0,60 prema 0,93).
- *Radne tačke:* AUROC 0,7 do 0,8 odgovara maloj stopi otkrivanja pri 1% lažnih uzbuna (TPR@1% FPR, konkurentni: tekst na D 0,19, dobavljač na E 0,22). Na samom vrhu liste preciznost je visoka (P@100, konkurentni: tekst na D 0,78, dobavljač na E 0,80), ali ansambl taj vrh razrijedi (max: 0,47 i 0,46; zbir: 0,33 i 0,25); zato se pregled radi po komponentama (`s50`).
- *Slabe oznake s "čistim" ulazom* (bez kolona iz kojih se oznaka računa): nenadzirani rezultati i dalje ne prate crvene zastave (AUROC 0,46 do 0,52 za jednu ponudu; tekst 0,59 za visok odnos nagrada/procjena).
- *Pamćenje grafa:* embeddinzi parova ne razlikuju trening od testa (AUROC 0,51), pa nema pomaka distribucije zbog pamćenja.

**Djelatnost dobavljača, pretreniranje i anomalije.**
- *Djelatnost dobavljača (`s60`, `s62`).* Poznata je za 24% čvorova, ali za 80% test rubova. Pošteniji test razlikuje zamjenu firmom iz druge (F) i iz iste (G) djelatnosti. Mjera "F protiv G" (0,5 = slučajno): brojanje parova 0,52 / 0,51, TenderFuse bez djelatnosti 0,54 / 0,52, TenderFuse s djelatnošću 0,64 / 0,57 (konkurentni / DirectAgreement). Djelatnost dakle pomaže TenderFuse-u, ali jednostavan baseline po djelatnosti naručioca ga i dalje pretiče (0,73 / 0,65). Zamjena slučajnim dobavljačem naspram čistih postupaka: vidi kombinaciju niže.
- *Pretreniranje (`s63`).* Konkurentni: val/train 0,98 (rekonstrukcija) i 1,03 (moduliteti), bez pretreniranja. DirectAgreement: val/train 2,00, ali razmak postoji već u prvoj epohi i ne raste kroz epohe, što upućuje na vremenski pomak distribucije (val i test su kasniji periodi), a ne na pretreniranje. Provjereno po epohama (`s70`): razmak ne raste.
- *Označene anomalije i mapa (`s64`, `s70`).* Prag je gornjih 1% ocjene po grupi. Zbog izjednačenih ocjena u DirectAgreement označeno je 830 umjesto ~500 redova (415 ih ima ocjenu tačno jednaku pragu). Od 416 označenih zbog tabele, 414 dijeli jedan ponavljajući profil (415 istih redova), dakle to je obrazac, a ne 414 zasebnih anomalija. Svaka označena nabavka (`s70`) dobija obrazloženje u odnosu na slične postupke (isti tip i godina), a `s70` pravi i interaktivnu mapu i kartice nabavki.

**Kombinacija za dobavljača.** Težine su učene na validaciji na sintetičkim zamjenama dobavljača (nadzirano), a test samo mjeri; zato je to nalaz o komplementarnosti signala, a ne dio nenadziranog sistema. Slučajna zamjena dobavljača (E) protiv čistih, konkurentni / DirectAgreement: brojanje parova 0,87 / 0,89, TenderFuse + djelatnost 0,90 / 0,89, kombinacija bez TenderFuse-a 0,88 / 0,90, **kombinacija s TenderFuse-om 0,93 / 0,93**. U testu F protiv G ta kombinacija ne nadmašuje baseline po djelatnosti naručioca (0,65 / 0,56 prema 0,73 / 0,65).

**Profil djelatnosti naručioca.** Dodatni ulaz nije donio jasno poboljšanje na validaciji (F protiv G 0,62 prema 0,63; DirectAgreement 0,59 prema 0,58), pa je zadržan stariji model. Ovo je negativan rezultat.

**Objašnjenja.** Za izvor „tabela” doprinosi kolona računaju se iz autoencodera (udio u grešci rekonstrukcije), jer iz njega dolazi i ocjena. Za „tekst” i „dobavljač” faza `s71` navodi najsličnije ranije nazive naručioca, odnosno djelatnost dobavljača i historiju para. To opisuje historiju, a nije unutrašnji doprinos mreže.

**Nalazi po modelima**
1. *Sintetika, tip C (nagrada ≫ procjena):* autoencoder je najbolji tabelarni detektor (AUROC ≈ 0,93); FT-Transformer ga ne prelazi (≈ 0,79); ECOD i Isolation Forest su oko slučajnog.
2. *Graf:* kombinacija brojanja ranijih parova i GraphSAGE-a bolja je od oba pojedinačno, ali samo na sintetičkoj zamjeni pobjednika.
3. *Slabe oznake:* nenadzirani modeli ne prate crvene zastave (autoencoder AUROC 0,45 za jednu ponudu; ansambl je kontaminiran kolonama koje cure oznaku i ispod 0,5). Rijetkost nije isto što i rizik.
4. *Tekst (BERTić):* uz oznake poboljšava predikciju jedne ponude (≈ +0,03 AUROC), ali vjerovatno nosi vrstu nabavke (električna energija, vozila).
5. *Top-k:* autoencoder obogaćuje ekstremne odnose nagrada/procjena oko 15× iznad osnovne stope, tj. koristan je kao detektor grešaka unosa.

**Žalbe i pravni lijekovi.** Faza `s92` poredi ocjene s ovim nezavisnim ishodima; rezultat još nije prijavljen.

**Ograničenja**
- BERTić i GraphSAGE su zamrznuti ulazi u TenderFuse, pa komponente nisu trenirane zajedno od početka do kraja.
- Sastav ansambla i stratifikacija izabrani su nakon gledanja testnih rezultata (post-hoc), pa su ti brojevi vjerovatno optimistični.
- Uvećanje vrijednosti 5 do 50 puta (tip A) ansambl slabo otkriva (AUROC oko 0,56 do 0,69).
- Spajanje modaliteta pomaže kod neusklađenog naziva i dobavljača, ali ne kod brojčanih anomalija, gdje je sam autoencoder bolji.
- Konkurentni postupci ocijenjeni su za cijeli testni period, a DirectAgreement samo na uzorku od 50.000.
- Ocjena znači neuobičajenost, a ne korupciju ili nezakonitost.
- Sintetičke anomalije su izmišljene i favorizuju rekonstrukcijske modele.
- Oznake su crvene zastave, a ne potvrđene prevare.
- Pomak oznaka kroz vrijeme (jedna ponuda 43% → 52%; lom 2023. u odnosu nagrada/procjena).
- Bootstrap intervali pretpostavljaju nezavisnost postupaka istog naručioca.
- Kolone koje cure oznaku (`auction_count`, `IsAuctionOnline`) isključene su; moguće su i druge posredne.
- ~12,8% grupa ponuđača vezano samo preko `ExemptionId` nije u grafu.
- Anomalije D i E su također sintetičke; fuzijski model vidi sve tabelarne kolone (uključujući one iz kojih se računaju slabe oznake), pa je njegovo poređenje s oznakama optimističnije.
- Nivo grafa je postupak, a ne lot (oko 16% postupaka ima više pobjednika).
