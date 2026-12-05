# Exploration Metal (phase 7)

Rédigé le 2026-12-05 sur la branche `explore/metal`. Machine : Apple M5 Pro, macOS 27.2.
Toutes les mesures passent par le compilateur d'exécution (`newLibraryWithSource:`), comme le ferait un backend. Le compilateur hors ligne `xcrun metal` n'est pas installé, et on n'en a pas eu besoin.
Les sources d'essai et la façon de les lancer sont dans [`spikes/metal/README.md`](../spikes/metal/README.md). Aucune ligne n'est livrée : `hybpython.core.h` n'a pas été modifié. Le cœur passe à Metal à travers des variantes mécaniques écrites par `spikes/metal/variant.py`.

## Synthèse

| # | Question | Réponse |
|---|---|---|
| 1 | Le cœur compile-t-il en MSL derrière un prélude ? | **En partie.** Le cœur brut donne 445 erreurs. Il en reste 40 après des réécritures mécaniques, toutes classées, toutes avec un correctif connu. |
| 2 | `thing` sans union, pointé par un buffer `device` | **Oui**, lu et écrit au bit près. |
| 3 | `double` → `hyb_double` | **Oui**, par `#define` comme par `typedef`, à deux conditions : un `hyb_double` copiable trivialement, et des littéraux émis par `from_bits`. |
| 4 | Contexte de thread et cellule d'erreur | **Oui, sans toucher aux signatures du cœur.** L'adresse de la cellule est une *function constant*. C'est une variante de l'option C de D6, qu'on croyait impossible. |
| 5 | Pointeur `device` stocké dans un buffer | **Oui** : descripteur numpy à pas quelconque, liste atteinte par deux pointeurs, écriture à travers. |
| 6 | Temps de compilation | **Aucun problème.** À froid, ~0,1 s pour un programme avec `hyb_double` et ~0,18 s pour analyser tout le cœur (NVRTC : 0,1 à 0,3 s). À chaud, ~1 ms grâce au cache système. Ni archive binaire ni cache à nous. |
| 7 | Coût de `hyb_double` | saxpy **1,7×** float (limité par la bande passante : à 260 Go/s, l'émulation ne coûte rien) ; flou 3×3 **14×** float. Résultats identiques au bit près à ceux du CPU. |
| — | `hyb_metal_rt.cpp` réutilisable ? | **Oui comme base**, mais il est « all rights reserved » : il faut le relicencier en MIT (décision à prendre). Il manque une compilation synchrone et les *function constants*. |

**Recommandation : go.** Aucun critère d'arrêt n'est atteint. La phase 8 est de taille L, environ 8 à 12 jours ; le détail est en fin de note.

---

## Q1 — Le cœur en MSL

**Réponse : en partie.** Toutes les erreurs restantes relèvent de catégories connues, et chacune a un correctif mécanique, à part quelques fonctions qu'on refusera sous Metal.

Prélude candidat : `spikes/metal/hybpython.metal.h`. Il contient `<metal_stdlib>`, des macros `hyb_*` vides ou `constant`, `HYBPY_ON_DEVICE 1` et `HYBPY_HAS_ATOMIC_ADD_F64 0`. Les indices de thread, le trap, `printf` et le CAS n'y sont que des bouchons, juste assez pour compiler. Le noyau de test instancie `index_helper<thing,int,thing>::set/get` et `binary_op<add<thing,thing,thing>>::eval`, ce qu'atteint un kernel généré.

| Étape | Source | Erreurs |
|---|---|---|
| Cœur tel quel | `./mtl compile q1_core.metal` | 445 |
| Types seulement : `long long` → `long`, `double` → float | `q1_types.metal` (`variant.py types`) | 113 |
| Variante Metal, `double` → float | `q1_metal_float.metal` (`variant.py metal`) | 39 |
| Variante Metal, `double` → `hyb_double` avec les constructeurs de copie du C# | `q3_core.metal -DHYBD_ADDRESS_SPACE_COPIES` | 80 |
| Variante Metal, `hyb_double` copiable trivialement | `q3_core.metal` | **40** |

La variante `metal` fait trois choses, qui seraient valables pour toutes les cibles :

- Les membres statiques des traits (`const static bool value = …`) deviennent des `enum { value = … }`. MSL exige l'espace `constant` pour une variable de portée programme. Ce seul point causait 51 « implicit instantiation of undefined template » en cascade, et l'`enum` compile partout (`q1_sfinae*.metal`).
- `template<>` est ajouté aux spécialisations hors classe de `thing::as<T>`.
- `unsigned long` devient `ulong`. Comme MSL n'a que `long`, les spécialisations que CUDA écrit pour `long` et `long long` deviennent des doublons ; on les retire.

Les 40 erreurs restantes (`./mtl compile q3_core.metal`) :

| Nb | Erreur | Correctif |
|---|---|---|
| 13 + 5 | « derived classes are not supported » (`numpyndarray : numpyndarraybase`, les `binaryops` qui dérivent de `from_binary`), et par contrecoup « no member `data` in `numpyndarray<1>` » | Composition, ou membres et `using` recopiés : héritage sans virtuel, donc réécriture mécanique |
| 11 | Fonctions mathématiques absentes pour `hyb_double` : `fmod`×2, `remainder`, `hypot`, `expm1`, `log1p`, `erf`, `erfc`, `lgamma`, `tgamma` ; `powf` absent de l'espace global | Les porter depuis fdlibm/msun (même provenance que le reste de `hyb_double`), ou les refuser en première version |
| 4 + 1 | `conststr` construit depuis un littéral `constant char[N]` ; `hybstrcmp` sur une chaîne `constant` | Une surcharge `constant` sous `HYBPY_ON_METAL` |
| 2 + 1 | `+=` sur un membre d'union ; `device thing*` refusé comme attribut `buffer` | L'union de `thing` doit disparaître (Q2) : 92 accès aux champs dans le cœur, à passer par des accesseurs |
| 1 | `long + hyb_double` ambigu, dans le chemin CAS 64 bits des atomiques | Atomiques 64 bits refusées sous Metal (déjà prévu : `hasAtomic64 = false`) |
| 1 | `hyb_double` → `signed char` | Un opérateur de conversion de plus dans `hyb_double` |
| 1 | « template specialization requires `template<>` » | Un cas que la variante n'a pas attrapé |

Restrictions de MSL relevées en route : pas de `double` ni de `long long` ; une variable de portée programme doit être `constant` ; pas de classes dérivées ; une union à membre non trivial perd son constructeur de copie, et un type qui contient une union ne peut pas être pointé par un `device T*` en paramètre ; un littéral chaîne est un `constant char[]` ; un littéral flottant sans suffixe est un `float` ; `half` est un nom de type ; le `this` d'une fonction membre est dans l'espace par défaut.

**Sous-ensemble minimal qui marcherait dès maintenant** : tout le cœur, sauf l'héritage, l'union de `thing`, les 11 fonctions mathématiques et les atomiques 64 bits.

**Conséquence pour la phase 8.** Le cœur peut rester unique pour les trois cibles. Les réécritures (traits en `enum`, `template<>`, composition au lieu de l'héritage, `thing` sans union) sont du C++ valable sous CUDA et HIP. Elles doivent laisser le PTX identique, ce que `tests/ptx_equiv.py` et `golden_dump.py` vérifient. Seuls `conststr` et les mathématiques passent par `#if` Metal.

## Q2 — `thing` sans union

**Réponse : oui.**

`spikes/metal/q2_thing.metal` : `struct thing { long _type; ulong _w[2]; }`, 24 octets, la même taille que la version CUDA. Les accesseurs `as_int`, `as_double` et `as_complex` passent par `as_type<>`, et les `of_*` construisent un `thing`. Le noyau lit un `device const thing*` et écrit un `device thing*`.

```
$ ./mtl q2
q2: int -42, double 2.5, complex (0.20000000000000001, -7), none type 0 -> ok (bit-exact)
```

**Conséquence.** Le marshaller hôte (`Runtime/Thing.h`) garde sa disposition. Seul le côté device change : les 92 accès aux champs de l'union passent par des accesseurs, ce qui vaut aussi sous CUDA.

## Q3 — `double` → `hyb_double`

**Réponse : oui**, avec deux conditions.

- **`#define double hyb_double`** et **`typedef hyb_double pyfloat`** compilent tous les deux (`q3_define.metal`, avec ou sans `-DVIA_MACRO`). `double` est réservé en MSL, mais un `#define` peut quand même le remplacer (`q3_keyword.metal`). Le premier échec venait d'une fonction de test nommée `half`, qui est un type MSL.
- **Condition 1 : `hyb_double` doit être copiable trivialement.** Le C# déclare un constructeur de copie par espace d'adressage. Or le `this` d'une fonction membre const est dans l'espace par défaut, auquel aucun de ces constructeurs ne se lie (`q3_constcopy.metal -DHYBD_ADDRESS_SPACE_COPIES` : « no matching constructor »). De plus, ils suppriment le constructeur de copie de l'union qui contient un `hyb_double`. Sans eux, on passe de 80 à 40 erreurs. Le C# y gagnerait aussi.
- **Condition 2 : les littéraux.** En MSL, un littéral sans suffixe est un `float` :

```
$ ./mtl q3
q3: hyb_double(0.1) = 0.10000000149011612 (bits 3fb99999a0000000); from_bits = 0.10000000000000001; CPython 0.1 = 0.10000000000000001
```

  Le code généré doit donc émettre `hyb_double::from_bits(0x3FB999999999999AUL)`, comme le C# (`MMW:1021-1026`). C'est le rôle prévu de `TargetDialect::floatLiteral`. Le cœur contient 4 littéraux inexacts en float : `1e-09`, e, pi et tau. Ils passent par `from_bits` ou par une macro de constante.
- `hyb_double` seul se compile en ~60 ms (`q3_hybdouble_alone.metal`).

**Licences.** `spikes/metal/hyb_double.metal.h` reprend la région « fp64 emulation » de `Transcoder.Core/hybridizer.metal.h`. Elle dérive de Berkeley SoftFloat 3 (addition, soustraction, multiplication, racine carrée) et de fdlibm / FreeBSD msun (exp, log, trigonométrie, fonctions hyperboliques). Pour la publier sous MIT, il faut garder la notice BSD-3-Clause de SoftFloat et la notice de Sun pour fdlibm, dans l'en-tête du fichier et dans un `THIRD-PARTY-NOTICES`.

**Conséquence.** Le prélude Metal définit `double` comme `hyb_double`, et le transcodeur émet les constantes flottantes par `from_bits`. Il faut copier `hyb_double` sans les constructeurs par espace d'adressage.

## Q4 — Contexte de thread et cellule d'erreur (D6)

**Réponse : oui, sans changer une seule signature du cœur.**

`spikes/metal/q4_context.metal` : l'adresse GPU de la cellule d'erreur est une *function constant*, `constant ulong hybpy_error_cell [[function_constant(0)]]`. Elle est fixée à la création du pipeline (`MTLFunctionConstantValues`). N'importe quelle fonction la convertit en `device atomic_int*` par `reinterpret_cast`, ce que MSL accepte. `raise_error` y fait le même compare-and-swap que CUDA (`atomicCAS(&hybpython_raised, 0, code)`), trois appels sous le kernel, comme `py_index_in`.

```
$ ./mtl q4
q4: cell at 0x10000018300; library 0.8 ms, specialization + pipeline 1.0 ms
q4: out = [12 14 0 ... 12 14 0], error cell = -1 (expected -1, the IndexError code)
```

Le source ne change pas, donc le cache de bibliothèque s'applique. En revanche, le code GPU dépend de la valeur de la constante :

```
$ Q4_SHIFT=17 ./mtl q4      # la cellule à une autre adresse
q4: cell at 0x10000029300; library 0.7 ms, specialization + pipeline 41.2 ms
```

Dans un processus neuf, la première allocation Metal tombe à la même adresse (0x10000018000 à chaque essai). Le backend alloue donc la cellule en tout premier, à l'`init`, une seule pour tout le processus. C'est suffisant, parce que `launch` attend la fin du kernel puis lit la cellule (`CUDAPython.cpp:1189-1209`) : il n'y a jamais deux lancements en vol. Le code GPU est alors réutilisé d'un processus à l'autre.

Le cœur n'utilise ni les indices de thread ni la mémoire partagée, et il n'alloue rien : son seul besoin de contexte est la cellule. Les indices (`threadIdx`…) ne servent que dans le code généré. Le transcodeur peut donc passer un `hyb_thread&` aux seules fonctions qu'il génère, comme le C# (`MMW:138-139`), sans toucher aux 131 sites d'émission `hybpython::` ni aux opérateurs du cœur.

**Conséquence pour D6.** Je propose de remplacer la recommandation A par **C′ + A restreint** : *function constant* pour la cellule, et contexte passé aux seules fonctions générées. L'option B (poison) devient inutile. La phase 8 rétrécit nettement : le diff mécanique sur tout le cœur disparaît. `TRAP()` devient « écrire un code réservé dans la cellule, puis rendre une valeur par défaut », comme prévu.

## Q5 — Pointeur `device` stocké dans un buffer

**Réponse : oui.**

`spikes/metal/q5_pointer.metal` : un seul buffer est lié, le bloc d'arguments. Il contient deux descripteurs numpy `{data, shape, strides}` et un pointeur vers une liste `{size, data}`, dont les éléments sont des `thing`. Le kernel lit `x` avec un pas de 8 octets (une vue sur un élément sur deux), multiplie par l'élément de la liste atteint à travers deux pointeurs, écrit `y`, puis réécrit un élément de la liste.

```
$ ./mtl q5
q5: 1024/1024 elements right through descriptor pointers, item written back = 42 (expected 42)
q5: gpuAddress of x = 0x10000018000 (the value the marshaller writes in the descriptor)
```

Les buffers atteints par adresse sont rendus résidents par `useResource:usage:`. Sans cela (`Q5_NO_RESIDENCY=1`), l'essai passe aussi ici, mais Apple ne le garantit pas : il faut garder la résidence. `hyb_metal_rt.cpp` la gère déjà avec un `MTLResidencySet` sous macOS 15 et plus, et `useResources` par encodeur avant (`rt.cpp:277-330`, `:1749`).

**Conséquence.** Le marshaller garde sa disposition : la valeur à écrire est `MTLBuffer.gpuAddress`. Le plan prévoyait un bloc d'arguments unique en `[[buffer(0)]]`, et l'essai le valide.

## Q6 — Temps de compilation

**Réponse : pas de problème.** C'est comparable à NVRTC à froid, et quasi nul à chaud. Il n'y a besoin ni d'archive binaire ni de cache à nous.

Metal a deux caches système, par utilisateur, qui persistent entre processus : la bibliothèque est indexée par le source et les options, le code GPU par l'AIR (plus les *function constants*). `--salt` rend le source et l'AIR uniques pour mesurer à froid.

| Mesure | Froid | Chaud (même processus) | Chaud (nouveau processus) |
|---|---|---|---|
| `q7_perf.metal` (prélude + `hyb_double` + 4 kernels), bibliothèque | 69–77 ms | 0,1 ms | 0,6 ms |
| pipeline `blur_d` / `saxpy_d` (`hyb_double`) | 28,5 ms | 0,1 ms | 0,6 ms |
| pipeline `blur_f` (float) | 13,8 ms | 0,1 ms | — |
| pipeline d'un kernel qui appelle `exp`, `sqrt` et `/` en `hyb_double` (`q3_hybdouble_alone`) | 115 ms | 0,1 ms | 0,7 ms |
| Tout le cœur (168 Ko, 4 496 lignes), jusqu'à ses 40 erreurs | 168–180 ms | — | — |

Commandes : `./mtl compile q7_perf.metal --salt --kernel blur_d --repeat 2`, et `./mtl compile q3_core.metal --salt`.

Estimation pour un kernel généré : environ 0,2 à 0,3 s à froid (analyse du cœur, puis code GPU de 30 à 120 ms selon les fonctions `hyb_double` appelées), et ~1 ms à chaud. NVRTC met 0,1 à 0,3 s. On est très loin du seuil d'arrêt de 10 s.

**Conséquence.** `Backend::compile` peut appeler `newLibraryWithSource` pour obtenir le journal. L'intermédiaire reste le source MSL, et `loadModule` recompile en tombant dans le cache (~0,5 ms). Une `MTLLibrary` ne se sérialise pas sans archive binaire, et ce n'est pas nécessaire.

## Q7 — Coût de `hyb_double`

**Réponse : 1,7× sur un saxpy, 14× sur un flou 3×3**, avec des résultats exacts au bit près.

`spikes/metal/q7_perf.metal` contient les mêmes kernels en version template, instanciés pour `float` et pour `hyb_double`. On garde le meilleur temps de 5 séries de 20 dispatchs (10 pour le flou).

```
$ ./mtl q7
q7: saxpy hyb_double vs host double (no FMA): 16777216/16777216 bit-exact
q7: saxpy  n=16M  float 0.908 ms (222 GB/s)  hyb_double 1.551 ms (260 GB/s)  ratio 1.7x
q7: blur hyb_double vs host double: 0 interior pixels differ
q7: blur   2048x2048  float 0.165 ms  hyb_double 2.299 ms  ratio 14.0x
```

- **saxpy** : le kernel est limité par la mémoire. En `hyb_double`, il déplace deux fois plus d'octets et atteint 260 Go/s, soit la bande passante de la puce : l'émulation est masquée. Le facteur 1,7 vient de la taille des données, et le même code en `float64` sur CUDA paierait la même chose.
- **Flou 3×3** : 8 additions et une division par pixel. Il est limité par le calcul en `hyb_double` : ~16 Gflop/s émulés, contre une version float elle-même limitée par la mémoire. C'est l'ordre de grandeur à annoncer pour un kernel arithmétique en `float64`.
- **Exactitude** : saxpy et flou donnent les mêmes bits que le CPU compilé sans FMA (`-ffp-contract=off`). Les opérations élémentaires de `hyb_double` sont arrondies correctement, et pas de simples approximations.

**Conséquence pour D1.** Garder `hyb_double` par défaut, comme décidé : il est exact, et gratuit dès que le kernel est limité par la mémoire, ce qui est le cas des usages numpy typiques. Le mode simple précision (option C de D1) reste un ajout utile pour les kernels arithmétiques, avec un gain de ~10×. Il n'est pas nécessaire en première version.

## `hyb_metal_rt.cpp` comme base du MetalBackend

**Réponse : oui, comme base.** Ce n'est pas réutilisable tel quel.

Ce que le fichier apporte déjà (`Hybridizer/Runtime/CUDAImports/Hybridizer.Backends.METAL/native/`, 2 044 + 192 lignes) :

- un registre des allocations indexé par adresse GPU ;
- la résidence (`MTLResidencySet` et le repli `useResources`) ;
- la mémoire hôte projetée (`host_register` : buffer `bytesNoCopy` sur les pages qui contiennent la plage). C'est exactement `Backend::mapHost`, et c'est le mode naturel sur une mémoire unifiée ;
- les streams et les événements, `memcpy`/`memset`, `mem_get_info`, l'occupation ;
- un journal des erreurs de commande, et `os_log` sous macOS 15.

La correspondance avec `Runtime/Backend.h` est directe : `alloc`/`release`/`toDevice`/`toHost`/`memoryInfo`/`mapHost`/`launch`/`synchronize`.

Ce qui manque ou gêne :

1. **Licence** : l'en-tête dit « (c) HYBRIDIZER -- all rights reserved ». Le reprendre dans ce dépôt MIT suppose de le relicencier. C'est possible, puisqu'il a le même titulaire, mais c'est une décision à prendre.
2. **metal-cpp** : il en dépend (en-têtes Apple, Apache-2.0). Il faut soit les embarquer avec leur notice, soit réécrire en Objective-C++ (`.mm`), que `setup.py` sait compiler avec clang. Je recommande l'Objective-C++ : pas de dépendance, et un fichier de taille comparable.
3. **API de module** : le source est compilé au premier lancement (`rt.h:123-125`). Il faut une compilation synchrone qui rend le journal (déjà noté dans le plan), et la création du pipeline avec des *function constants* (Q4).
4. **À retirer** : les points d'entrée hérités (`MetalRunner`, preuves de concept), le tas device (`new T[n]` du C#, inutile ici) et la numérotation `gpuError_t` du runtime CUDA.

**Conséquence.** On part d'une copie allégée de `rt.cpp` (~1 200 lignes utiles), adaptée à l'interface `Backend`. On ne garde pas l'ABI C : le backend est compilé dans l'extension.

---

## Recommandation : go

Aucun critère d'arrêt n'est atteint :

- Q1 a un reste fini et classé : 40 erreurs, dont 18 viennent du seul héritage ;
- le temps de compilation vaut celui de NVRTC.

Deux résultats réduisent la phase 8 par rapport au plan :

- la cellule d'erreur en *function constant* (Q4) supprime le diff de signatures sur tout le cœur ;
- le cache système de Metal (Q6) dispense d'un cache disque.

### Forme de la phase 8

| Lot | Fichiers | Taille |
|---|---|---|
| 1. Cœur portable, PTX inchangé | `hybridizer/include/hybpython.core.h` : traits en `enum`, `template<>`, composition au lieu de l'héritage, `thing` sans union par accesseurs, `long`/`long long` sous macro, constantes flottantes. Vérifié par `ptx_equiv.py` et `golden_dump.py --check` | M, 2–3 j |
| 2. Prélude Metal | `hybridizer/include/hybpython.metal.h` (indices sur `__hyb`, cellule en *function constant*, `TRAP`, CAS 32 bits, refus des atomiques 64 bits et de `print`) ; `hybridizer/include/hyb_double.metal.h` copiable trivialement, avec les notices ; aiguillage dans `hybpython.cuh` ; `THIRD-PARTY-NOTICES` | S–M, 1–2 j |
| 3. Transcodeur | `TargetDialect` Metal : `floatLiteral` par `from_bits`, espaces d'adressage `device`, kernel à bloc d'arguments unique en `[[buffer(0)]]` déballé en locales, `hyb_thread&` passé aux fonctions générées ; refus explicites (`print`, atomiques 64 bits, fonctions mathématiques non portées) | M, 2–3 j |
| 4. MetalBackend | `Backends/Metal/MetalBackend.mm` tiré de `rt.cpp` (registre, résidence, `mapHost`, compilation synchrone, pipeline spécialisé), `hybridizer.metal` côté Python, `backends()` qui explique l'absence de Metal | M, 2–3 j |
| 5. Tests et paquet | golden de la cible Metal (le MSL généré, vérifiable sur toute plateforme), `tests/coverage.py` et `samples/run_all.py` sur le Mac, roue `macosx_*_arm64` avec `-framework Metal`, job macOS dans `gpu.yml` | S–M, 1–2 j |

**Total : L, environ 8 à 12 jours**, dont la moitié dans les lots 1 et 3. Les fonctions mathématiques `hyb_double` manquantes (`erf`, `lgamma`, `expm1`, `log1p`, `hypot`, `fmod`…) sont refusées en première version ; les porter depuis msun coûterait environ 1 jour de plus.

## Décisions ouvertes

1. **Relicencier `hyb_metal_rt.cpp` en MIT** pour en tirer le backend. La décision D8 couvre `hyb_double`, pas le runtime.
2. **D6** : adopter « cellule en *function constant* + contexte passé aux seules fonctions générées » à la place de l'option A.
3. **Réécritures du cœur partagé** (composition au lieu de l'héritage, `thing` sans union) dans le header commun, sous garde PTX identique, plutôt qu'une copie Metal du cœur. C'est ce que je recommande.
4. **Fonctions mathématiques absentes** : les refuser en première version (recommandé), ou porter msun tout de suite.
5. **Version minimale de macOS** : 15 (ensembles de résidence, `os_log`) ou plus ancienne avec le repli `useResources`. Cela fixe l'étiquette de la roue.
6. **Mode `float32`** (option C de D1) : à garder pour plus tard. Q7 montre un gain de ~10× sur les kernels arithmétiques, et aucun sur les kernels limités par la mémoire.
