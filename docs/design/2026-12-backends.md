# Plan : backends HIP et Metal

> Les fichiers de `spikes/` que cette note cite sont restés dans le monorepo privé : ils n'ont pas été repris dans ce dépôt.

Rédigé le 2026-12-04, à partir du monorepo privé Hybridizer.
L'arbre est sur `chore/392-hybridizer-copyright`, soit `feature/runtime-backends` (791e6559) plus un commit qui ne change que les lignes de copyright : les numéros de ligne cités valent pour les deux.
Le backend Metal C# (PR #368) est déjà fusionné dans cet arbre ; je l'ai lu sur place, pas sur `origin/feature/metal-backend` (les fichiers ne diffèrent que par la ligne de copyright).

Chemins abrégés :

- `PCAPI/` = `Hybridizer/Python/HybridPython/PythonCAPI/`
- `cuh` = `Hybridizer/Python/HybridPython/PythonWrapper/Resources/hybpython.cuh`
- `metal.h` = `Transcoder.Core/hybridizer.metal.h`
- `rt.cpp`, `rt.h` = `Hybridizer/Runtime/CUDAImports/Hybridizer.Backends.METAL/native/hyb_metal_rt.{cpp,h}`
- `MMW` = `Hybridizer.Application/Transcoder.Metal/MetalMethodWriter.cs`

Rien n'a été compilé ni exécuté pour ce plan : tout ce qui touche à hiprtc, à ROCm et au compilateur MSL est marqué « non vérifié ».


> **Ce document a été écrit dans le monorepo privé, avant l'extraction.** Les chemins `PCAPI/` désignent désormais la racine de ce dépôt, et `cuh` correspond à `hybridcuda/hybpython.cuh`. Les numéros de ligne de `CUDAPython.cpp` et `setup.py` ont un peu bougé à l'extraction (la recherche du header hors du paquet et sa copie ont été supprimées).

## Décisions du 2026-12-04 (elles priment sur le reste du document)

| Sujet | Décision | Conséquence sur le plan |
|---|---|---|
| D8 Édition et licence | Version open source, pour tester si le modèle est viable. Personne ne paie pour la version Python aujourd'hui. Licence **MIT**, au nom de Hybridizer, sans année. | `hyb_double` et la partie fdlibm de `Transcoder.Core/hybridizer.metal.h` seront publiés sous MIT au moment du portage Metal. Il faudra ajouter les attributions Berkeley SoftFloat 3 et fdlibm (`metal.h:241-243`). |
| D1 `double` sous Metal | **Émuler le double comme Hybridizer** : `hyb_double` partout, option A. | Le mode simple précision (option C) n'est pas retenu pour l'instant. `atomic_add` sur 64 bits reste refusé en première version. |
| D3 Chargement des backends | **Chargement dynamique partout où c'est possible**, CUDA compris : `dlopen` de `libcuda` et de NVRTC, avec `cuGetProcAddress` pour les symboles versionnés (`cuCtxCreate_v4`). Même chose pour HIP (`libamdhip64`, `libhiprtc`). | Une roue se construit sans toolkit, et `import` réussit sans GPU ; c'est `init(backend=…)` qui dit ce qui manque. Metal est un framework système toujours présent ; le charger dynamiquement n'apporte rien sur macOS. Le choix « B pour CUDA » de la section D3 est abandonné. |
| D4 Nom | Distribution PyPI **`hybridizer-python`**, car `hybridizer` est pris par un projet sans rapport (Janelia, dernière publication en 2015). Import **`hybridizer`**, et `hybridizer.cuda`, `hybridizer.hip` ou `hybridizer.metal` pour ce qui est propre à un backend. | `hybridcuda` n'a jamais été publié sur PyPI (vérifié le 2026-12-04 : 404) : pas de paquet coquille ni d'alias à maintenir. Le renommage peut être propre et se faire avec l'API neutre de la phase 4. L'option A de la section D4 (« projet PyPI existant ») reposait sur une hypothèse fausse. |
| Dépôt | `hybridizer-io/hybridizer-python-gpu`, **privé** jusqu'au passage en public. Il part d'un commit unique, sans l'historique du monorepo. | La phase 9 (extraction) est faite en avance. La partie de la phase 1 qui fait entrer le header dans le paquet aussi ; le découpage du header reste à faire. La règle « rien ne remonte au-dessus de `PCAPI/` » est vraie par construction. D7 : les projets .NET du monorepo récupèrent `hybpython.cuh` depuis ce dépôt (subtree ou copie figée). |
| C# | Il n'y en a plus du tout : le paquet est en C++ et en Python. | La voie .NET (`PythonWrapper`, `HybridPythonGenerator`…) reste dans le monorepo et n'entre pas dans ce plan. |

Au passage en public : archiver `hybridizer-io/hybridizer-python` (version publique MIT de 2021) avec un lien vers ce dépôt, et garder les tests GPU déclenchés depuis l'infrastructure privée (aucun runner auto-hébergé attaché au dépôt public).

---

## 0. Ce qu'il faut retenir avant de lire le reste

1. **HIP est un portage, Metal est un second runtime.** HIP compile le même C++ que CUDA : le travail se limite au prélude, au backend hôte et au packaging. Metal remet en cause quatre hypothèses du header (`double`, un seul espace d'adressage, une variable globale d'erreur, `union` dans `thing`). Je propose donc une phase d'exploration Metal avec critères d'arrêt avant d'engager l'implémentation.
2. **La direction proposée tient, avec trois amendements :**
   - `TargetDialect` ne suffit pas pour Metal : il faut aussi un *contexte de thread* passé aux fonctions device et aux helpers du header, comme le fait le C# (`MMW:38-40`, `metal.h:66-74`). C'est le poste le plus lourd.
   - Le marshalling doit sortir de `CUDAPython.cpp` **avant** l'interface `Backend`, et le transcodeur doit devenir importable sans bibliothèque GPU : c'est ce qui permet de faire tourner le test de non-régression du code généré sur n'importe quelle machine, Mac compris.
   - Le header doit entrer dans le paquet dès la phase 1. Aujourd'hui il vit hors de `PCAPI` (`setup.py:150-152`) et c'est la principale dépendance au monorepo.
3. **Deux décisions ne sont pas techniques** et bloquent l'ouverture du code : la politique d'édition (HIP et Metal sont aujourd'hui réservés aux clients sous licence côté C#) et la licence de `hyb_double`, qui vit dans `Transcoder.Core`, hors de la partie MIT.

---

## 1. Architecture cible

### 1.1 Vue d'ensemble

```
hybridcuda/                      paquet Python (nom discuté en D4)
  __init__.py                    API neutre + alias CUDA, choix du backend
  _core.<so|pyd>                 transcodeur + marshalling, aucune bibliothèque GPU
  _cuda.<so|pyd>                 CudaBackend : driver CUDA + NVRTC      (Linux, Windows)
  _hip.so                        HipBackend : HIP + hiprtc              (Linux)
  _metal.so                      MetalBackend : Metal                   (macOS arm64)
  include/
    hybpython.cuh                aiguillage : prélude de la cible, puis le cœur
    hybpython.core.h             sémantique Python, neutre
    hybpython.cuda.h             prélude CUDA
    hybpython.hip.h              prélude HIP
    hybpython.metal.h            prélude Metal
hybcuda.py                       intrinsèques (inchangé pour l'utilisateur)
hybridcuda_ast.py                inchangé
```

`_core` charge un backend par `import` Python et récupère un `Backend*` dans une `PyCapsule`. C'est le chargeur de Python qui fait le `dlopen` : pas de dépendance nouvelle, et la logique `os.add_dll_directory` de `hybridcuda/__init__.py` (lignes 78-111, 221-222) reste où elle est, appliquée au seul module `_cuda`.

### 1.2 `TargetDialect` (transcodeur)

Nouveau fichier `PCAPI/Transcoder/TargetDialect.h`. Une structure de données, pas une hiérarchie : les points de variation relevés dans le code sont des chaînes.

```cpp
struct TargetDialect
{
    const char* name;              // "cuda" | "hip" | "metal" ; écrit dans hc["target"]

    // --- assemblage du module (CUDAKernelWriter.cpp) ---
    const char* includeLine;       // "#include <hybpython.cuh>\n"            :957
    const char* deviceQualifier;   // "__device__ "  (metal : "")             :713, 835, 863, 975, 901
    const char* entryLinkage;      // "extern \"C\" \n" (metal : "")           :993
    const char* entryQualifier;    // "__global__ void" (metal : "kernel void") :994

    // --- instructions (Hybridizer.cpp) ---
    const char* sharedDeclFormat;  // "__shared__ %s %s [ %lld ] ;"           :1030

    // --- types et littéraux ---
    const char* floatTypeName;     // "double" ; metal : "hyb_double" ou "float" (D1)
    std::string (*floatLiteral)(double value, const char* pyrepr);
                                   // identité sur cuda/hip ; metal : from_bits   Hybridizer.cpp:304-348

    // --- contexte de thread : vide sur cuda/hip ---
    const char* contextParam;      // metal : ", thread hyb_thread& __hyb"
    const char* contextArg;        // metal : ", __hyb"

    // --- forme du point d'entrée ---
    enum EntryStyle { PlainParameters, ArgumentBlock } entryStyle;

    // --- capacités : un refus nommé au transcodage, pas une erreur de compilation ---
    bool hasFunctionPointers;      // lambda en argument de launch
    bool hasPrint;
    bool hasAtomic64;
    bool hasTrap;                  // faux : TRAP() devient un code d'erreur
};

const TargetDialect* DialectNamed(const std::string& name);   // nullptr si inconnue
```

Deux writers pour l'assemblage, derrière une seule classe `CUDAKernelWriter` qui garde son nom tant que le renommage ne paie pas son diff :

- `CStyleModuleWriter` : le corps actuel de `GetModule()` (`CUDAKernelWriter.cpp:948-1023`), `GetLambdaCUDA()` (`:848-945`) et `DeclareFunctionPrototype()` (`:707-730`), paramétré par le dialecte. Sert CUDA et HIP, comme `HipMethodWriter` hérite de `CudaMethodWriter` en ne surchargeant que des noms (`Hybridizer.Application/Transcoder.Hip/HipMethodWriter.cs:8-73`).
- `MetalModuleWriter` : point d'entrée `kernel`, bloc d'arguments, attributs de threadgroup, contexte `__hyb` (modèle : `MMW:79-135`).

Le dialecte est choisi par `processfunction(fn, target=...)` et transmis à `CUDAKernelWriter::BuildModule` (`CUDAKernelWriter.h:96`) puis à `HybridPython_CreateHybridizer` (`HybridPythonWriter.h:19-34`, appelé en `CUDAKernelWriter.cpp:1205`).

### 1.3 `Backend` (runtime hôte)

Nouveau fichier `PCAPI/Runtime/Backend.h`. Le périmètre est celui des ~35 appels relevés dans `CUDAPython.cpp` et `CUDAJIT.cpp`, pas celui d'`IGpuRuntime` (plus de 70 méthodes, `Hybridizer.Runtime/GpuRuntime/IGpuRuntime.cs:23-179`) : flux, événements et pair-à-pair ne servent pas ici.

```cpp
namespace hybpy {

typedef uint64_t devptr;     // CUdeviceptr, hipDeviceptr_t, ou gpuAddress d'un MTLBuffer (rt.h:12-17)

struct Status
{
    int code;                // 0 = succès ; sinon le code natif du backend
    std::string name;        // "CUDA_ERROR_LAUNCH_FAILED", "hipErrorOutOfMemory"...
    std::string hint;        // ce que SetCudaError ajoute aujourd'hui (CUDAPython.cpp:81-94)
    bool ok() const { return code == 0; }
};

struct CompileRequest
{
    std::string source;
    std::map<std::string, std::string> headers;   // nom -> contenu (GetHybPythonHeaders, CUDAPython.cpp:390-399)
    std::vector<std::string> defines;             // KernelDefines, CUDAPython.cpp:410-416
};

struct CompileResult
{
    std::string intermediate;   // PTX ; vide sur hip et metal
    std::string binary;         // cubin ; objet hiprtc ; sur metal, le source MSL complet
    std::string log;
};

struct KernelArg { const void* data; size_t size; size_t align; };

struct LaunchSpec
{
    unsigned grid[3], block[3];
    unsigned sharedBytes;
    void* stream;                       // opaque ; 0 = flux par défaut
    const KernelArg* args; int nargs;
};

class Module;                           // opaque, possédé par le backend

class Backend
{
public:
    virtual ~Backend() {}
    virtual const char* name() const = 0;
    virtual const TargetDialect* dialect() const = 0;

    // contexte
    virtual Status init(int device) = 0;                      // hybridcuda_initcuda, CUDAPython.cpp:681-713
    virtual uint64_t contextId() const = 0;                   // remplace generation + CUcontext, :593-611

    // compilation
    virtual Status compile(const CompileRequest&, CompileResult*) = 0;         // GeneratePTX, CUDAJIT.cpp:78-166
    virtual Status link(const std::string& intermediate, std::string* binary,
                        std::string* log) = 0;                // GenerateModule, CUDAJIT.cpp:175-241 ; identité ailleurs

    // modules
    virtual Status loadModule(const void* image, size_t size, Module** out) = 0;   // :2022, :2046
    virtual void   unloadModule(Module*) = 0;                                      // :625, :669
    virtual Status functionPointer(Module*, const char* symbol, void** out) = 0;   // :2064-2087 ; « non pris en charge » ailleurs

    // mémoire
    virtual Status alloc(size_t bytes, devptr* out) = 0;                // cuMemAlloc
    virtual Status release(devptr) = 0;                                 // cuMemFree
    virtual Status toDevice(devptr dst, const void* src, size_t n) = 0; // cuMemcpyHtoD
    virtual Status toHost(void* dst, devptr src, size_t n) = 0;         // cuMemcpyDtoH
    virtual Status mapHost(void* host, size_t n, devptr* out) = 0;      // MapData, CUDAJIT.cpp:254-263
    virtual void   unmapHost(void* host) = 0;                           // UnMapData, CUDAJIT.cpp:265-268

    // lancement et erreurs
    virtual Status launch(Module*, const char* kernel, const LaunchSpec&) = 0;   // :2058, :2090-2092
    virtual Status synchronize() = 0;                                            // cuCtxSynchronize, :2097
    virtual Status readRaised(Module*, int* code, bool clear) = 0;               // hybpython_raised, :2119-2131
};

} // namespace hybpy
```

Notes de conception :

- `KernelArg` porte taille et alignement. CUDA et HIP n'en ont pas besoin (`cuLaunchKernel` reçoit `void**`, `CUDAPython.cpp:2090-2092`), Metal oui pour remplir son bloc d'arguments. `MarshalForType` connaît déjà la taille : il renvoie `current + sizeof(...)` (`CUDAPython.cpp:1480-1500`).
- `readRaised` cache la différence la plus structurante : une variable globale du module sous CUDA (`cuh:162-164`, lue par `cuModuleGetGlobal`), une cellule dans un buffer lié sous Metal.
- `contextId()` remplace la paire génération + `cuCtxGetCurrent` du cache de modules (`CUDAPython.cpp:593-611`). Le cache lui-même (`CachedModule`, `:597-679`) devient neutre et reste dans `_core`.
- Le marshalling (`struct Marshaller`, `CUDAPython.cpp:771-1711`) prend un `Backend&` et ne voit plus aucun type CUDA. Ses champs `CUdeviceptr` (`:888-891`, `:919`, `:931`) deviennent `devptr`.

### 1.4 Organisation des fichiers

| Aujourd'hui | Cible | Phase |
|---|---|---|
| `PythonWrapper/Resources/hybpython.cuh` (3 364 lignes) | `PCAPI/hybridcuda/include/hybpython.{cuh,core.h,cuda.h}` | 1 |
| `PCAPI/Transcoder/CUDAKernelWriter.cpp` | inchangé + `Transcoder/TargetDialect.{h,cpp}` | 2 |
| `PCAPI/CUDAPython.cpp` (2 252 lignes) | `PCAPI/Module.cpp` (points d'entrée Python), `Runtime/Marshaller.{h,cpp}`, `Runtime/ModuleCache.{h,cpp}`, `Runtime/Backend.h` | 3 |
| `PCAPI/CUDAJIT.{h,cpp}` | `PCAPI/Backends/Cuda/CudaBackend.cpp` ; les types `thing`/`pytype` de `CUDAJIT.h:17-97` vont dans `Runtime/Thing.h` | 3 |
| — | `PCAPI/Backends/Hip/HipBackend.cpp`, `include/hybpython.hip.h` | 5 |
| — | `PCAPI/Backends/Metal/MetalBackend.mm` (ou `.cpp`, voir D3), `include/hybpython.metal.h`, `Transcoder/MetalModuleWriter.cpp` | 8 |

À supprimer en chemin plutôt qu'à maintenir : `PythonCAPI.vcxproj*` et `PythonCAPI-2.7.vcxproj*`, qui listent les sources à la main (`PythonCAPI.vcxproj:193-209`) et pointent vers `..\PythonWrapper\Resources` (`:108`). Leur dernier commit est un instantané d'import (`ee6a6e7f`) et le build passe par `setup.py`. À confirmer avec toi avant suppression : je n'ai pas vérifié que personne ne les ouvre encore.

---

## 2. Phases

Chaque phase est une suite de petits commits au format Lore (AGENTS.md). Tailles : S < 300 lignes de diff, M < 1 000, L < 3 000, XL au-delà.

### Phase 0 — Filet de non-régression (aucun changement de code produit)

> **Faite le 2026-12-04.** `tests/golden_dump.py`, `tests/ptx_equiv.py`, `tests/golden/cuda/` (238 kernels : 212 cas de couverture, 19 de `gpu_endtoend.py`, 7 samples ; 208 transcrits, 30 refusés) et le stade 5 de `verify.py`. Sur la 3060 Ti : `--check` vert deux fois, et aussi dans l'ordre inverse (aucun état ne fuit d'un appel à l'autre) ; deux empreintes PTX faites dans des processus séparés donnent 0 écart sur 208, donc NVRTC est déterministe et la garde de la phase 1 tient. La garde attrape bien un changement : un fichier de référence modifié à la main donne 1 écart, le générateur modifié d'un espace en donne 208. Différences avec ce qui suit : une seule paire `.cu` + index JSON par groupe plutôt qu'un `.json` par cas ; quatre kernels de `gpu_endtoend.py` définis dans une fonction ne sont pas atteignables par nom et ne sont pas enregistrés ; aucun kernel enregistré ne passe par le nommage `lambda_%p`.

**Fichiers** : nouveaux `PCAPI/tests/golden_dump.py`, `PCAPI/tests/golden/cuda/*.cu` (+ un `.json` par cas), `PCAPI/tests/ptx_equiv.py` ; `tests/verify.py` gagne un stade.

**Contenu**
- `golden_dump.py` parcourt le registre `CASES` de `coverage.py` (`tests/coverage.py:85`, rempli en `:148`, 213 cas), les kernels de `gpu_endtoend.py` et les sept samples, appelle `processfunction`, et écrit `hc["cuda"]`, `kernelname`, `argtypes`, `raises`. Les cas refusés enregistrent le message de refus : il fait partie du comportement.
- Deux normalisations, pas plus : les adresses `%p` des lambdas (`CUDAKernelWriter.cpp:429` et `:854`) et le chemin de fichier dans `raises`, réduit à son nom de base.
- Les fichiers de référence sont commités. Ce sont eux qui rendront lisible, dans chaque PR des phases 1 à 4, la preuve « rien n'a bougé ».
- `ptx_equiv.py` compile chaque cas avec `cudajitcode` sur deux arbres et compare les empreintes de `hc["ptx"]`. Le PTX n'est pas commité (il dépend du toolkit).

**Critère de fin** : sur la 3060 Ti (image Docker `hyb-pyport-test:cuda13`), `golden_dump.py --check` est vert deux fois de suite, et `ptx_equiv.py` entre le commit de base et lui-même donne 0 écart. Ce second point vérifie l'hypothèse que NVRTC est déterministe, que je n'ai pas testée. S'il ne l'est pas, on se rabat sur `verify.py` complet comme garde de la phase 1.

**Taille** : S (hors fichiers de référence générés).

### Phase 1 — Découper le header, sans changer un octet de PTX

> **Faite le 2026-12-04.** `hybridcuda/include/` contient `hybpython.cuh` (l'aiguillage), `hybpython.cuda.h` (prélude CUDA, 123 lignes) et `hybpython.core.h` (le cœur, 3 299 lignes, sans nom CUDA hors commentaires). Les primitives sont des macros qui redonnent exactement les jetons d'origine plutôt que des fonctions `hyb_inline`, ce qui rend le « PTX identique » évident et pas seulement probable. Il a fallu une primitive de plus que dans le tableau : `hyb_hd_both`, pour la déclaration `__host__ __device__ T as() const`. Sur la 3060 Ti : PTX identique sur les 208 kernels entre `6130d8a` et l'arbre découpé ; `verify.py` vert sur ses 5 stades ; 7 samples sur 7 ; paquet installé hors de l'arbre de sources ; `HYBRIDCUDA_HYBPYTHON_CUH` donne le même PTX ; sdist complet. La comparaison de PTX attrape bien un changement : une modification du cœur change le PTX de 32 kernels, une modification du prélude celui de 186. NVRTC résout bien les `#include` imbriqués parmi les en-têtes qu'on lui passe. Les points 3 (projets .NET) et 4 (workflow) ne s'appliquent plus depuis l'extraction.

**Fichiers** : `cuh` découpé et déplacé ; `PCAPI/setup.py:134-158` (`copy_runtime_header` disparaît) et `:269` ; `PCAPI/MANIFEST.in:15` ; `PCAPI/CUDAPython.cpp:328-399` (`ReadHybPython`, `GetHybPythonHeaders`) ; `tests/verify.py:44-60` et `tests/offline_check.cu` ; `.github/workflows/python-release.yml:39` et l'étape « Stage the runtime header » ; côté .NET, les références au fichier dans `HybridPythonGenerator/HybridPythonGenerator.csproj`, `HybridPythonGenerator/Runtime.resx`, `PythonWrapper/PythonWrapper.csproj`, `PythonWrapper/IntrinsicModules.resx`.

**Contenu, en quatre commits**
1. *Découpe sur place.* `hybpython.cuh` devient l'aiguillage (`#include` du prélude puis du cœur). Vont dans `hybpython.cuda.h` : les macros `hyb_*` et les typedefs NVRTC (`cuh:14-69`), la cellule `hybpython_raised` (`:162-164`). Le cœur ne garde que des appels à des primitives que le prélude définit :

   | Primitive du prélude | Remplace | Lignes de `cuh` |
   |---|---|---|
   | `hybpy_raise_cas(code)` | `atomicCAS(&hybpython_raised, 0, code)` | 231-235 |
   | `hybpy_trap()` | `asm("trap;")` + `__builtin_unreachable()` | 277-284, 3325-3361 |
   | `hybpy_thread_x()`, `hybpy_block_x()`... | `threadIdx.x`, `blockIdx.x`, `blockDim.x`, `gridDim.x` | 319-322 |
   | `hybpy_atomic_add_*`, `hybpy_atomic_cas_*` | `atomicAdd`, `atomicCAS`, `__longlong_as_double` | 1791-1920 |
   | `hybpy_printf(...)` | `::printf` | 2877-2983, 3365 |
   | `HYBPY_ON_DEVICE` | `__CUDA_ARCH__` | 231, 277, 1844, 1865, 1902 |

   Les primitives sont `hyb_inline` et se réduisent, sous CUDA, exactement à l'expression d'origine.
2. *Le header entre dans le paquet* (`PCAPI/hybridcuda/include/`). `ReadHybPython` ne cherche plus `../PythonWrapper/Resources` (`CUDAPython.cpp:361-362`) ; `GetHybPythonHeaders` renvoie les trois fichiers. NVRTC résout les `#include` imbriqués parmi les en-têtes qu'on lui passe par nom (`nvrtcCreateProgram`, `CUDAJIT.cpp:96`) : à confirmer par le test, je ne l'ai pas essayé avec deux niveaux.
3. *Les projets .NET suivent le fichier* (chemins des `.csproj` et `.resx`). Voir D7 : c'est le seul point de cette phase qui touche du code hors paquet.
4. *Le workflow* ne copie plus le header depuis l'extérieur du paquet.

**Critère de fin** : `ptx_equiv.py` donne 0 écart sur les 213 cas + end-to-end + samples (3060 Ti) ; `verify.py` vert, stade 2 compris (`nvcc` hôte + device, `tests/verify.py:184-200`) ; `golden_dump.py --check` vert (le source généré ne dépend pas du header) ; `pip install .` depuis une copie de `PCAPI` seule, hors monorepo, puis `samples/run_all.py`.

**Taille** : M (beaucoup de lignes déplacées, peu de lignes écrites).

### Phase 2 — `TargetDialect`, source CUDA identique à l'octet

> **Faite le 2026-12-04.** `Transcoder/TargetDialect.{h,cpp}` : six champs (`name`, `includeLine`, `deviceQualifier`, `entryLinkage`, `entryQualifier`, `sharedQualifier`), et le dialecte CUDA reprend les chaînes à l'identique. J'ai écarté les champs prévus pour Metal (`contextParam`, `floatLiteral`, `entryStyle`, capacités) : ils arriveront avec Metal, sous la forme qu'il demandera vraiment. Le dialecte passe par `CUDAKernelWriter(dialect)` et `Hybridizer::_dialect`. `processfunction(fn, target="cuda")` et `processlambda(fn, target=...)` refusent une cible inconnue avec un `ValueError` qui liste les cibles connues. `hc["target"]` est ajouté. Le cache `__hybrid_cuda__` d'un lambda n'est réutilisé que s'il a été transcrit pour la cible du lanceur. Sur la 3060 Ti : les 208 `.cu` sont identiques à l'octet, seuls les trois index gagnent `"target": "cuda"` ; `verify.py` vert sur ses 5 stades ; 7 samples sur 7. **Bug préexistant constaté :** `processlambda` et le passage d'un lambda à `launch` répondent « not implemented » sur Python 3.12, déjà au commit `7e75839` : ils passent encore par le désassembleur de bytecode. Le cache par cible n'est donc pas couvert par un test. Les intrinsèques par cible (D5, option C) sont faits dans un commit séparé : `@intrinsic("nom", metal="autre")` et `@intrinsic_type(...)` de même ; `None` comme nom par défaut veut dire « aucune autre cible » ; une cible sans nom est refusée au transcodage, par son nom. Ce travail a révélé un bug préexistant : un type intrinsèque était émis sous son nom Python et non sous le nom C++ déclaré. Il est corrigé dans le commit suivant, en commençant par le test.

**Fichiers** : `Transcoder/TargetDialect.{h,cpp}` (nouveaux) ; `Transcoder/CUDAKernelWriter.{h,cpp}` (`:707-730`, `:831-845`, `:848-945`, `:948-1023`, `:1205`) ; `Transcoder/Hybridizer.{h,cpp}` (`:99-131`, `:304-348`, `:1030`) ; `Transcoder/HybridPythonWriter.{h,cpp}` ; `Transcoder/HybridPythonResult.h:120-124` ; `CUDAPython.cpp:146-173` (`processfunction` accepte `target`).

**Contenu**
- Le dialecte CUDA reproduit les chaînes actuelles, espaces doubles compris (`"__device__  %s  %s ("`, `CUDAKernelWriter.cpp:835`).
- `IsIntrinsic` (`Hybridizer.cpp:107-131`) accepte un nom C++ ou un dictionnaire par cible (D5).
- Le dictionnaire `__hybrid_cuda__` qu'un lambda garde en cache sur l'objet fonction (`CUDAKernelWriter.cpp:943`, relu en `CUDAPython.cpp:1458-1478`) est indexé par cible : sans cela un lambda transcodé pour CUDA serait resservi tel quel à une autre cible.
- `hc["target"] = "cuda"` est ajouté au dict. C'est le seul changement observable, et `golden_dump.py` l'enregistre.
- Aucun dialecte autre que CUDA n'est encore enregistré : `processfunction(fn, target="hip")` répond « cible inconnue ».

**Critère de fin** : `golden_dump.py --check` vert, donc source généré identique à l'octet sur 213 cas + end-to-end + samples. Le test n'a toujours pas besoin d'exécuter un kernel, mais il a encore besoin de l'extension liée à CUDA : il tourne en Docker sur la machine hybridizer.

**Taille** : M.

### Phase 3 — Sortir le marshalling, introduire `Backend`, scinder l'extension

> **Faite le 2026-12-05.** (1) `Runtime/Marshaller.h` et `Runtime/Thing.h`, déplacés sans changement. (2) `Runtime/Backend.h` plus `Backends/Cuda/CudaBackend.cpp` : le cœur ne nomme plus CUDA ; les erreurs reviennent dans un `Status` dont le *kind* choisit le message (mêmes messages qu'avant) ; le cache de modules est indexé par `contextId()`. (3) **À la place de la scission `_core`/`_cuda`**, conformément à D3 : `Backends/Cuda/CudaApi.{h,cpp}` déclare les 25 appels driver et les 11 appels NVRTC, et les charge par `dlopen`/`LoadLibraryEx` au premier usage, sous les noms versionnés de `cuda.h` 13.0 (repli sur `cuCtxCreate_v2`). L'extension se construit sans toolkit et s'importe sans driver. `processfunction` tourne sur Mac, et la CI hébergée vérifie le code généré sur Linux, macOS et Windows : il est identique sur les trois. (4) **Bug préexistant corrigé, test d'abord :** le NVRTC de pip ne trouvait pas `libnvrtc-builtins` (pas de RUNPATH), donc aucune compilation n'aboutissait depuis une roue ; les builtins sont désormais préchargés. (5) Le test des vues qui se chevauchent passe sous CUDA dans les deux modes : je n'ai donc pas fusionné les plages en mode `map`, et le test reste comme garde pour HIP et Metal. Mesure A/B du coût d'un lancement dans un même conteneur : pas d'écart mesurable, environ 27 µs sans tableau avant comme après. Non fait : `CUDAPython.cpp` n'est pas renommé `Module.cpp`, et le cache de modules n'est pas sorti dans son propre fichier (cosmétique). Non testé : Windows à l'exécution, et un driver antérieur à CUDA 13.

**Fichiers** : `CUDAPython.cpp` éclaté (table du §1.4) ; `CUDAJIT.{h,cpp}` → `Backends/Cuda/CudaBackend.cpp` ; `setup.py:213-234` (deux `Extension` : `_core` sans `libraries`, `_cuda` avec `["cuda","nvrtc"]`) ; `hybridcuda/__init__.py:221-247` ; `tests/run.sh` inchangé.

**Contenu, dans cet ordre**
1. Déplacer `Marshaller` dans son fichier, à l'identique (commit de pur déplacement).
2. Remplacer ses appels `cu*` par `Backend&` ; écrire `CudaBackend` en y déplaçant le code existant. `hybridcuda_launch` (`CUDAPython.cpp:1832-2166`) garde sa structure.
3. Rendre le cache de modules neutre (`Module*`, `contextId()`).
4. Scinder le binaire : `_core` et `_cuda`. `__init__.py` importe `_core`, et `_cuda` à la demande.
5. Ranger au passage les deux `#include <cuda.h>` de `CUDAPython.cpp:13` et `:501` et le `nvrtc.h` de `:500`, qui n'ont plus rien à faire dans le cœur.

**Bug préexistant possible, à traiter test d'abord** : en mode `map`, deux vues qui se chevauchent sont enregistrées séparément et tout repose sur la tolérance de CUDA à `CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED` (`CUDAJIT.cpp:250-263`). Le mode `copy`, lui, fusionne les plages (`FinishCopies`, `CUDAPython.cpp:961-1035`). Aucun autre backend ne promet cette tolérance. Je propose que le marshaller fusionne les plages dans les deux modes ; écrire d'abord le test qui passe deux vues dont la seconde déborde la première d'une page, le voir échouer ou passer sous CUDA, puis décider.

**Critère de fin**
- `import hybridcuda; hybridcuda.processfunction(f)` fonctionne sur le Mac, sans CUDA : `golden_dump.py --check` devient un test sans GPU, exécutable en CI hébergée (ubuntu, macOS, Windows).
- `grep -n "cu[A-Z]\|CU_\|nvrtc" PCAPI/Module.cpp PCAPI/Runtime/` ne renvoie rien.
- `verify.py` et `samples/run_all.py` verts sur la 3060 Ti ; le stade « leaks » de `gpu_endtoend.py` (`:596-630`) inchangé.
- Mesure avant/après du coût fixe d'un lancement (README, « What it costs » : environ 0,03 ms) : l'appel virtuel ne doit pas se voir.

**Taille** : L. C'est la phase la plus risquée pour CUDA : 35 appels changent de place.

### Phase 4 — API Python neutre, noms CUDA en alias

> **Faite le 2026-12-05, avec la décision D4.** Le paquet s'appelle `hybridizer` (distribution `hybridizer-python`) ; l'extension est `hybridizer._hybridizer`. Les intrinsèques sont importables par `from hybridizer import threadIdx` (module `hybridizer/intrinsics.py`). `hybridizer.cuda` regroupe ce que seul CUDA a : `initcuda`, `cudajitcode`, `ptxlinkcode`. L'API neutre : `init(backend=None)` (variable `HYBRIDIZER_BACKEND`, sinon le premier backend utilisable ; lève une erreur avec la raison de chaque backend), `backends()` qui renvoie `(nom, utilisable, détail)`, `compile(hc, boundscheck=True)`, et les clés `source`, `intermediate`, `binary`, `log` et `linklog`, les clés CUDA restant écrites pour la cible `cuda`. Écart avec le plan : **aucun alias `hybridcuda` ni `hybcuda`**, puisque rien n'a jamais été publié sous ces noms (PyPI 404, dépôt de samples jamais créé). `hybridcuda_ast.py` devient `hybridizer_ast.py` et reste hors du paquet, pour que `tests/run.sh` tourne sans extension compilée. Supprimé : `processfunctionsource`, qui ne faisait que lever « DEPRECATED ». `disassemble` et `inspect` deviennent `_disassemble` et `_inspect`. Laissés tels quels : les notebooks de 2021, qui utilisent l'ancienne API. Vérifié sur la 3060 Ti : `verify.py` 5/5, 7 samples sur 7, référence identique sauf un message de refus qui nomme `hybridizer.intrinsic` ; `pip install .` sans toolkit, puis les samples et `doctor.py` lancés depuis `site-packages`.

**Fichiers** : `PCAPI/Module.cpp` (table des méthodes, aujourd'hui `CUDAPython.cpp:2189-2217`) ; `hybridcuda/__init__.py` ; `PCAPI/PYPI.md`, `../README.md`, `samples/README.md` ; `tests/gpu_endtoend.py` (un stade « alias »).

**Contenu** (noms à trancher en D4)

| Neutre | Alias conservé | Remarque |
|---|---|---|
| `init(backend=None, device=0)` | `initcuda()` | `initcuda` renvoie toujours le `CUresult` entier (`CUDAPython.cpp:712`) |
| `compile(hc, boundscheck=True)` | `cudajitcode(hc[, False])` puis `ptxlinkcode(hc)` | sur une cible non CUDA, les deux alias lèvent une erreur qui nomme `compile` |
| `processfunction(fn, target=None)` | — | `target` par défaut : celle du backend initialisé, sinon `"cuda"` (comportement actuel) |
| `launch(...)` | — | signature inchangée (`:2196-2210`) |
| `hc["source"]`, `hc["intermediate"]`, `hc["binary"]`, `hc["log"]` | `hc["cuda"]`, `hc["ptx"]`, `hc["cubin"]`, `hc["nvrtclog"]`, `hc["linkerinfo"]` | même objet sous deux clés ; les clés CUDA ne sont écrites que pour la cible `cuda` |
| `backends()` → liste des backends chargeables, avec la raison pour ceux qui ne le sont pas | — | remplace l'essentiel de `samples/doctor.py` pour le diagnostic |

`init(backend=None)` choisit dans l'ordre : variable `HYBRIDCUDA_BACKEND`, puis le premier backend dont l'import et `init` réussissent (`cuda`, `hip`, `metal`).

**Critère de fin** : les sept samples et les tests passent sans modification (alias) ; un stade nouveau refait `saxpy` avec `init`/`compile`/`hc["binary"]` ; `golden_dump.py` identique sauf les clés ajoutées. 3060 Ti.

**Taille** : M.

### Phase 5 — HIP

**Fichiers** : `include/hybpython.hip.h` ; `Backends/Hip/HipBackend.cpp` ; `Transcoder/TargetDialect.cpp` (une entrée) ; `setup.py` ; `tests/run_gpu.sh` (variante ROCm) ; `tests/coverage.py` (colonne par cible, voir ci-dessous).

**Contenu**
- *Dialecte HIP* : identique à CUDA au nom près. HIP-Clang fournit `__device__`, `__global__`, `__shared__`, `threadIdx` et `__syncthreads` ; c'est ce sur quoi repose déjà `Transcoder.Hip/hybridizer.hip.h:3` (`#include <hip/hip_runtime.h>`). Non vérifié sous hiprtc.
- *Prélude HIP*, points à régler, tous non vérifiés :
  - `hybpy_trap()` : `asm("trap;")` est du PTX. `__builtin_trap()` est le candidat. Le header HIP C# garde `asm("trap;")` derrière une option (`hybridizer.hip.h:96-99`) : il n'a donc probablement jamais été compilé avec.
  - Les typedefs `int64_t` de la branche NVRTC (`cuh:46-57`) entreront en conflit si hiprtc inclut `<cstdint>` de lui-même (`long` contre `long long` sous Linux). Le prélude HIP doit inclure `<cstdint>` et ne rien redéfinir.
  - `__longlong_as_double` (`cuh:1917-1921`) : à remplacer par le transtypage par union déjà utilisé en `cuh:3142-3151`.
  - `printf` device : sur la RX 9060 XT le hostcall est indisponible (carte sur un port PCIe du chipset, sans atomiques PCIe ; note mémoire « hybridizer-machine-gpus »). Il faut l'équivalent de `-mprintf-kind=buffered`. Si hiprtc ne l'accepte pas, `hasPrint = false` et `print` est refusé au transcodage sur HIP.
  - `atomicAdd(double*)` et `atomicCAS(unsigned long long*)` : supposés présents dans HIP.
- *`HipBackend`* : `hipInit`, `hipDeviceGet`, `hipCtxCreate` ou l'API sans contexte, `hiprtcCreateProgram`/`hiprtcCompileProgram`/`hiprtcGetCode`, `hipModuleLoadData`, `hipModuleGetFunction`, `hipModuleGetGlobal` (pour `hybpython_raised`), `hipModuleLaunchKernel`, `hipMalloc`/`hipMemcpyHtoD`/`hipMemcpyDtoH`, `hipHostRegister` + `hipHostGetDevicePointer`. `link()` est l'identité : hiprtc produit directement un objet chargeable.
- *Chargement* : voir D3. Recommandation : `dlopen` de `libamdhip64.so` et `libhiprtc.so` avec des prototypes déclarés dans `HipBackend.cpp`, comme le fait le C# par P/Invoke (`Hybridizer.Backends.HIP/hip.cs`).
- *Pointeurs de fonction* (lambda en argument de `launch`) : `hasFunctionPointers = false` sur HIP tant qu'un test ne prouve pas le contraire. Le README (section « Limits ») dit déjà la fonctionnalité indisponible sur les Python actuels.
- *`arrays="map"`* : dépend de `hipHostRegister` sur ce matériel. Si l'enregistrement échoue, repli sur `copy` (voir D2 : les deux modes ont le même contrat au retour de `launch`).
- *`coverage.py`* : le champ `works` devient par cible. Un cas vert sous CUDA et rouge sous HIP est enregistré comme tel, avec son message, comme la matrice C# (`docs/feature-matrix.md`).

**Critère de fin** : sur la RX 9060 XT, dans `rocm/dev-ubuntu-24.04:7.2.4` avec `--device /dev/kfd --device /dev/dri` : `gpu_endtoend.py` vert, `coverage.py` sans désaccord avec la colonne HIP, `samples/run_all.py` vert. Sur la 3060 Ti : `golden_dump.py`, `ptx_equiv.py` et `verify.py` toujours verts. `golden/hip/` est créé et commité.

**Taille** : M pour le code, plus un temps de mise au point sur matériel que je ne sais pas estimer (voir risques).

### Phase 6 — Packaging et CI à deux backends

> **Faite le 2026-12-05.** Une roue par plateforme, construite sans aucun toolkit GPU (Linux manylinux_2_28, Windows x64, macOS arm64), qui sert CUDA et HIP. La version de NVRTC exigée est fixée par le paquet (`NVRTC_SERIES` = 13.0), et non plus par la machine de build. `release.yml` construit les roues et le sdist, vérifie la roue Linux sur une machine sans GPU (`tests/no_gpu_check.py`), lance les samples depuis la roue installée sur la 3060 Ti puis sur la RX 9060 XT, et publie sur PyPI pour un tag ; la release à blanc passe entièrement. `gpu.yml` lance à la demande toute la suite sur les deux cartes, à partir des sources, et passe. Les jobs GPU ne tournent que tant que le dépôt est privé : le groupe de runners de l'organisation refuse les dépôts publics, ces jobs sont donc sautés au lieu d'attendre. Ils n'utilisent que des images publiques. `gpu.yml` a révélé un bug préexistant, corrigé test d'abord (`2e52ad0`, `f64c985`) : les fonctions device étaient émises dans l'ordre de leurs adresses mémoire. La vérification des références tourne désormais sous quatre dispositions mémoire (`HYBRIDIZER_SCRAMBLE`). Reste à faire par Antoine : déclarer le trusted publisher sur PyPI.

Détail au §4. **Critère de fin** : une roue Linux installée par `pip` dans un conteneur vierge fait tourner les samples sur la 3060 Ti *et*, dans l'image ROCm, sur la RX 9060 XT ; `import hybridcuda` réussit sur une machine sans aucun GPU et `backends()` dit pourquoi chacun est indisponible. **Taille** : M.

### Phase 7 — Exploration Metal, avec critères d'arrêt

Aucune livraison : un répertoire `PCAPI/spikes/metal/` jetable et une note de résultats. Chaque question est un petit fichier `.metal` compilé par `newLibraryWithSource` sur le Mac.

| # | Question | Pourquoi elle bloque | Si la réponse est non |
|---|---|---|---|
| 1 | Le cœur du header compile-t-il en MSL ? (296 `template`, paramètres template-template `cuh:2828`, variadiques `cuh:3216-3260`, spécialisations complètes) | Tout le reste en dépend. Côté C#, certains kernels à délégués ne compilent pas en MSL 4.1 (note mémoire « metal-branches-comparison »). | Arrêt, ou sous-ensemble : tableaux typés seulement, sans `thing`. |
| 2 | `thing` sans `union` | Une `union` rend la structure invalide comme pointé d'un buffer `device` (`metal.h:36-41`), et `thing` en a deux (`cuh:669-692`). Or les listes sont des tableaux de `thing` en mémoire device. | `thing` = `{ long type; ulong bits[2]; }` avec accesseurs `as_type<>` : 134 accès aux champs à réécrire dans le cœur. |
| 3 | `#define double hyb_double` passe-t-il ? | 174 occurrences de `double` dans le cœur. Le C# réécrit par expression régulière (`MetalTypeWriter.cs:55-57`), ce qui laisse penser que non. | Un typedef `hybpython::pyfloat` dans le cœur (diff mécanique, PTX identique sous CUDA). |
| 4 | Contexte de thread | MSL n'a pas de variable globale modifiable : `raise_error` (96 appels avec `py_index_in`) et `TRAP()` (43 appels) doivent atteindre la cellule d'erreur. | Voir D6. |
| 5 | Un pointeur `device` stocké dans un buffer se déréférence-t-il ? | Descripteurs numpy et listes (`CUDAPython.cpp:1255-1300`, `:1368-1400`). | Acquis côté C# (`rt.h:12-17`, résidence `rt.cpp:277-279`) ; à reproduire avec nos structures. |
| 6 | Temps de compilation du header par Metal | NVRTC met 0,1 à 0,3 s (README, « cudajitcode »). | Cache disque du binaire, ou arrêt si > 10 s. |
| 7 | Coût de `hyb_double` sur un saxpy et un flou | Décide D1. | — |

**Critère de fin** : la note répond aux sept questions avec le source d'essai. Décision go/no-go prise avec toi. **Taille** : M en temps, zéro ligne livrée.

### Phase 8 — Metal

> **Décisions du 2026-12-05, après la phase 7** (note : `docs/metal-exploration.md`, branche `explore/metal`) : go.
> 1. Le runtime Metal du C# (`hyb_metal_rt.cpp`) est relicencié en MIT ; ce qu'on en dérive ici est sous MIT.
> 2. D6 : la cellule d'erreur passe par une constante de pipeline, et le contexte de thread n'est passé qu'aux fonctions générées. Cela remplace l'option A.
> 3. Le header commun est adapté (composition au lieu de l'héritage, `thing` sans union), avec un PTX inchangé sous CUDA. Il n'y a pas de copie séparée pour Metal.
> 4. Les fonctions mathématiques absentes pour `hyb_double` sont refusées par leur nom en première version, puis portées ensuite. `erf`, `erfc` (fdlibm `s_erf.c`) et `expm1` (déjà là pour `sinh`) le sont le 2026-12-05 : `black_scholes` tourne sous Metal. Sous 1,25, le résultat est identique bit à bit au `s_erf.c` compilé sur le CPU ; au-delà, il s'en écarte d'au plus 3 ulp, par l'`exp` de `hyb_double`. Contre `math.erf` de macOS : 4 ulp au plus pour `erf`, 7 pour `erfc`, 1 pour `expm1`. Les huit dernières suivent le même jour, et Metal n'en refuse plus aucune : `log1p`, `asinh`, `acosh`, `atanh` et `hypot` depuis msun (2 ulp au plus contre macOS), `remainder`, `gamma` et `lgamma` depuis CPython, qui les calcule lui-même sur toutes les plateformes (`remainder` exacte, 9 ulp au plus pour les deux autres, près des pôles). `gamma` a demandé de remplacer `pow`, qui passait par `exp(y log x)` et perdait des centaines d'ulp sur `pow(y, x - 0.5)`, par le `e_pow.c` de fdlibm : 1 ulp au plus.
> 5. macOS 15 au minimum. Le 2026-12-05, `tests/metal_compile.py` compile en MSL 3.2, avec le Xcode 16.4 du runner hébergé `macos-15`, le source de chaque kernel enregistré : 208 sur 209, le dernier étant un refus voulu (un intrinsèque dont l'orthographe Metal est un stub). Le job `metal-macos15` de `ci.yml` le refait à chaque push. Rien n'y tourne : le GPU de ce runner est le périphérique paravirtuel d'Apple, qui n'est pas de la famille Apple7 et ne sait pas créer de residency set. L'exécution sous macOS 15 reste donc non testée.

Suppose un « go ». Contenu aligné sur le backend C#, écarts signalés.

| Sujet | Choix C# | Choix Python proposé | Écart |
|---|---|---|---|
| `double` | `hyb_double`, IEEE-754 logiciel exact (`metal.h:218-229`, `:699-741`) ; constantes par `from_bits` (`MMW:1021-1026`) | Idem par défaut ; mode simple précision sur demande (D1) | Le mode simple est un ajout |
| Espaces d'adressage | Tout pointeur de paramètre de kernel est `device` (`MMW:114-117`) ; les pointeurs qui peuvent viser la pile deviennent des paramètres template (`MMW:186-190`) | **Tout ce qu'un `thing` peut désigner vit en mémoire `device`** : listes locales et `shared()` sont pris dans une arène device, par thread ou par threadgroup | Oui. `thing` efface les types, donc l'astuce template du C# ne s'applique pas. Coût : `shared()` n'utilise pas la vraie mémoire threadgroup. |
| Erreurs | Pas de globale : un drapeau dans l'en-tête d'un buffer lié, relu par le runtime à la fin (`metal.h:1901-1906`, `:1937` ; `rt.cpp:560-577`) | Une cellule en tête du bloc d'arguments, écrite par compare-and-swap sur `device atomic_int*`, lue par `readRaised` | Aucun sur le principe |
| Trap | — | `hasTrap = false` : `TRAP()` écrit un code réservé et renvoie une valeur par défaut. Une erreur de type devient une `RuntimeError` au lieu de tuer le contexte (README, « Traps ») | Amélioration propre à Metal |
| Atomiques | `int`, `uint`, `float` en `device` ; `float` en `threadgroup` à partir de MSL 4.1 ; CAS fort reconstruit sur le CAS faible (`metal.h:1605-1634`, `:1647-1650`) | Idem ; cellules de 8 et 16 bits par CAS sur le mot de 32 bits, comme `cuh:1865-1887` ; **cellules de 64 bits refusées** (`hasAtomic64 = false`) | Aligné. Or `float64` et `int64` sont les dtypes par défaut de numpy : voir D1 |
| Pointeurs de fonction | Aucun : délégués en foncteurs template, appels virtuels par `switch` sur l'identifiant de type (`metal.h:43-44`, `:1495-1497`) | Les lambdas écrits dans un kernel sont déjà des structs à `call` statique (`CUDAKernelWriter.cpp:707-727`) : rien à faire. Les lambdas passés à `launch` sont refusés par nom | Aligné |
| Indices de thread | Macros sur `__hyb` (`metal.h:76-88`), quatre attributs injectés (`MMW:127-130`) | Idem : `#define threadIdx (__hyb.tid)` dans le prélude | Aucun |
| Console | `os_log`, macOS 15 et plus (`metal.h:1396-1427`) | `hasPrint = false` en première version | Restriction |

Autres éléments :
- *Point d'entrée* : `ArgumentBlock`. Le kernel reçoit un seul buffer `[[buffer(0)]]` contenant la cellule d'erreur puis les arguments, et les déballe dans des locales. Le C# lie un buffer par argument (`MMW:114-118`), mais `launch` accepte ici jusqu'à 256 arguments (`CUDAPython.cpp:1840`) et Metal limite le nombre de buffers liés.
- *Backend hôte* : réutiliser `rt.cpp` plutôt que réécrire (D3). Il manque à son ABI une compilation synchrone qui rend le journal : aujourd'hui le source est compilé au premier lancement (`rt.h:123-125`).
- *`arrays="map"`* : D2.

**Critère de fin** : sur le Mac Apple Silicon : `gpu_endtoend.py` et `coverage.py` sans désaccord avec la colonne Metal, samples verts ou refus nommés ; `golden/metal/` commité ; `golden_dump.py` et les tests CUDA et HIP inchangés. **Taille** : XL. Le prélude et l'adaptation du cœur (contexte, `thing`, flottants) pèsent plus que le backend hôte.

### Phase 9 — Extraction vers un dépôt public

Détail au §4.3. **Critère de fin** : un clone du dépôt public, sans le monorepo, construit les roues, passe `golden_dump.py --check` en CI hébergée, et les tests GPU sont déclenchés depuis l'infrastructure privée. **Taille** : M.

---

## 3. Décisions ouvertes

### D1 — `double` sous Metal

Le `float` de Python est un `double` partout (`HybType.cpp:8`), et la lecture d'une cellule `float32` ressort en `double` (README, « Typed arrays »).

| Option | Pour | Contre |
|---|---|---|
| A. `hyb_double` partout | Résultats identiques à CPython, ce que `coverage.py` vérifie ; aligné sur le C# | Toute l'arithmétique flottante est logicielle, même sur des tableaux `float32` |
| B. `float` partout | Rapide | Écarts de l'ordre de 1e-7 avec CPython ; les tableaux `float64` (défaut numpy) doivent être refusés ou convertis ; c'est l'approche que tu as écartée côté C# |
| C. A par défaut, B sur demande : `processfunction(fn, target="metal", precision="single")` | Le comportement par défaut reste exact ; l'utilisateur qui veut la vitesse la demande en connaissance de cause | Deux colonnes de tests pour Metal |

**Recommandation : C**, à confirmer par la mesure de la phase 7. Raison : A seul rend Metal inutilisable pour le calcul, B seul rompt le contrat « le kernel est d'accord avec l'interpréteur ». En mode simple, un tableau `float64` est refusé par nom au lancement ; la vérification de dtype existe déjà (`CUDAPython.cpp:1546-1557`).

Conséquence à trancher en même temps : `atomic_add` sur des cellules de 64 bits. Refus (aligné C#), ou émulation par verrous répartis sur des `atomic_uint`. Je recommande le refus en première version.

### D2 — `arrays="map"` sous Metal

`newBufferWithBytesNoCopy` veut une adresse et une longueur alignées sur la page. Le runtime C# a déjà la réponse : il arrondit la plage aux pages de 16 Ko qui la contiennent et renvoie `gpuAddress + décalage` (`rt.cpp:1173-1189`, `:1275`).

| Option | Pour | Contre |
|---|---|---|
| A. Refuser `map`, n'offrir que `copy` | Simple | Copie inutile en mémoire unifiée ; `map` est le défaut de `launch` |
| B. Arrondir aux pages, comme le C# | Zéro copie ; code existant | Le GPU voit aussi les octets voisins sur les pages de bord ; non vérifié pour de la mémoire numpy issue de `malloc` (le C# le fait avec de la mémoire managée épinglée) ; deux tableaux sur une même page donnent deux buffers sur la même page |
| C. B, avec repli silencieux sur `copy` si l'enregistrement échoue | Le défaut marche toujours | Le coût d'un lancement dépend de l'allocation du tableau |

**Recommandation : C.** Le repli est invisible sémantiquement : dans les deux modes, « ce que le kernel a écrit est dans les tableaux quand `launch` rend la main » (README, « launch »). Il suppose la fusion des plages proposée en phase 3.

### D3 — Chargement des backends

| Option | Pour | Contre |
|---|---|---|
| A. Une extension, tout lié | État actuel | `import` échoue sans `libcuda` ; impossible d'avoir deux backends |
| B. Un module d'extension par backend, lié à ses bibliothèques, importé à la demande | Petit diff depuis `setup.py:213-234` ; pas de table de symboles à maintenir | Construire `_hip` dans le conteneur manylinux demande ROCm dans une image AlmaLinux 8 (non vérifié pour ROCm 7) ; la roue est liée à un soname ROCm |
| C. `dlopen`/`dlsym` des bibliothèques du vendeur | Roue construite sans toolkit ; tolère plusieurs versions majeures | Prototypes à déclarer soi-même ; symboles versionnés de CUDA (`cuCtxCreate` devenu `_v4` en CUDA 13, `CUDAPython.cpp:693-703`) |
| D. Une roue par backend (`hybridcuda-cuda`, `hybridcuda-hip`...) | Dépendances pip exactes | Trois projets PyPI, trois publications |

**Recommandation : B pour CUDA (rien ne change), C pour HIP, B pour Metal** (les frameworks sont toujours présents sur macOS). Raison : c'est le plus petit écart par rapport à ce qui marche, et le cas HIP est celui où lier à la construction coûte le plus. D reste possible plus tard sans toucher au code.

Pour Metal, sous-décision : **réutiliser `hyb_metal_rt.cpp`** (2 044 lignes, sous `CUDAImports`, MIT, miroir public `hybridizer-runtime-cudaimports`) ou écrire un backend Objective-C++ minimal. Je recommande la réutilisation : résidence, mémoire hôte mappée, pool et collecte des erreurs asynchrones y sont déjà mis au point. Elle introduit une dépendance de construction, les en-têtes `metal-cpp` d'Apple (`native/build.sh:4-15`), et demande deux ajouts à l'ABI en amont. Elle ne réintroduit pas de dépendance au monorepo si le source est pris au miroir public.

### D4 — Nom du paquet et de l'API

| Option | Pour | Contre |
|---|---|---|
| A. Garder `hybridcuda` | Projet PyPI et « trusted publisher » existants, samples publiés, zéro rupture | Un paquet nommé « cuda » qui tourne sur Metal |
| B. Nouveau paquet neutre, `hybridcuda` devenant une coquille qui le ré-exporte | Nom juste ; l'ancien continue de marcher | Deux projets PyPI à publier ; un nom à choisir et à réserver |
| C. Renommer sans coquille | Propre | Casse tout code existant |

**Recommandation : A jusqu'à l'extraction, B au moment de l'extraction (phase 9).** Renommer maintenant ajouterait un diff transversal à chaque phase. C contredit la compatibilité source.

Dans tous les cas : `hybcuda` reste importable ; les attributs `__hybrid_cuda__*` (`HybridPythonResult.h:120-124`) gardent leur nom, car des intrinsèques écrits par des utilisateurs les portent.

### D5 — Intrinsèques indépendants de la cible

Les noms `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, `syncthreads`, `shared`, `atomic_add` sont le vocabulaire portable. Le C# fait de même : le transcodeur émet les noms à la CUDA et chaque header de flavor dit ce qu'ils valent (`metal.h:4-8`).

| Option | Pour | Contre |
|---|---|---|
| A. Le nom C++ déclaré ne change pas ; le prélude de chaque cible le définit (`#define threadIdx (__hyb.tid)`, `#define __syncthreads() threadgroup_barrier(...)`) | `hybcuda.py` inchangé ; source CUDA identique | Les macros d'un prélude capturent des noms courts |
| B. Noms neutres émis (`hybpython::thread_idx()`) | Pas de macro | Change le source CUDA généré : la garde de la phase 2 ne tient plus |
| C. A, plus un dictionnaire par cible pour les intrinsèques des utilisateurs : `@intrinsic("atomicAdd", metal="hyb_atomic_add")` | Les intrinsèques maison deviennent portables un par un | `IsIntrinsic` lit une chaîne ou un dictionnaire |

**Recommandation : C.** Un intrinsèque sans entrée pour la cible courante est refusé par nom au transcodage. `shared()` reste reconnu par identité (`Hybridizer.cpp:927-967`) ; seule la déclaration émise change avec `sharedDeclFormat`.

### D6 — Contexte de thread sous Metal

MSL ne donne les indices de thread qu'au kernel et n'a pas de globale modifiable. Le C# passe un `hyb_thread& __hyb` en dernier paramètre de chaque fonction device (`MMW:138-139`, `:789`, `metal.h:66-74`).

| Option | Pour | Contre |
|---|---|---|
| A. Deux macros, `HYBPY_CTXP` et `HYBPY_CTXA`, vides sous CUDA/HIP, ajoutées à chaque helper du cœur qui peut lever, et `contextArg` émis par le transcodeur | Aligné sur le C# ; PTX identique sous CUDA, donc vérifiable | Diff mécanique sur tout le cœur et sur les 131 sites d'émission `hybpython::` de `Hybridizer.cpp` ; les opérateurs (8 dans le cœur) et conversions ne peuvent pas prendre de paramètre |
| B. Valeur empoisonnée : un tag `py_error` dans `thing`, propagé comme un NaN et signalé au premier point qui a le contexte | Peu de signatures changent | Sémantique différente ; les types natifs (`int`, `double`) ne peuvent pas porter le poison |
| C. Adresse GPU de la cellule gravée dans le source au moment de la compilation | Aucun paramètre | Suppose une conversion entier vers pointeur que MSL refuse probablement |

**Recommandation : A**, avec B limité aux opérateurs qui ne peuvent pas recevoir le contexte. À valider en phase 7 (question 4) : c'est le point dont dépend le plus la taille de la phase 8.

### D7 — Où vit le header pour les projets .NET

`hybpython.cuh` est aussi une ressource embarquée de `HybridPythonGenerator` et `PythonWrapper`. Soit ces projets pointent vers le nouvel emplacement dans le paquet (une seule source), soit ils gardent une copie figée. **Recommandation : pointer vers le paquet tant qu'on est dans le monorepo, copie figée à l'extraction**, puisque le README dit ces projets hors du périmètre de `hybridcuda`.

### D8 — Politique d'édition et licences (décision produit)

- Côté C#, l'édition gratuite reste CUDA seul, HIP et Metal étant réservés aux clients sous licence (note mémoire « gpu-runtime-common-import », option C du 2026-11-25). Ouvrir un `hybridcuda` qui fait HIP et Metal est un choix différent pour Python. À confirmer explicitement.
- `hyb_double` et toute la partie fdlibm vivent dans `Transcoder.Core/hybridizer.metal.h`, hors de `CUDAImports`. Les reprendre dans le prélude Metal revient à les publier. Le code dérive de Berkeley SoftFloat 3 et de fdlibm (`metal.h:241-243`) : attributions à ajouter.
- Tous les fichiers du paquet portent « (c) HYBRIDIZER -- all rights reserved » (`setup.py:1`, `cuh:1`). Licence à choisir ; les samples et `CUDAImports` sont en MIT.

---

## 4. Packaging, CI, extraction

### 4.1 Packaging

- **`setup.py`** : `cuda_paths()` lève `SystemExit` sans toolkit (`:33-37`) et s'exécute à l'import du fichier (`:58`). Il devient conditionnel : `_core` se construit toujours ; `_cuda` si un toolkit est trouvé ou si `HYBRIDCUDA_BACKENDS` le demande ; `_metal` sur `darwin` arm64. `write_build_info()` (`:114-131`) ne concerne que `_cuda`.
- **Dépendance NVRTC** : `nvidia-cuda-nvrtc` est aujourd'hui dans `install_requires` sous Windows et Linux (`:164-184`, `:260`). Je recommande de la laisser telle quelle. Un utilisateur AMD installe une roue NVIDIA inutile, mais `pip install hybridcuda` continue de suffire sur NVIDIA. L'alternative, un extra `hybridcuda[cuda]`, change l'expérience d'installation actuelle.
- **ROCm** : pas de dépendance pip. Avec D3-C, `_hip` cherche `libamdhip64.so` et `libhiprtc.so` dans `ROCM_PATH`, `/opt/rocm/lib`, puis le chemin du chargeur, et `backends()` dit ce qui manque.
- **cibuildwheel** (`pyproject.toml:12-35`) :
  - Linux x86_64 : inchangé pour CUDA (`before-all` `:27-31`, `repair-wheel-command` `:33`). Avec D3-C, rien à installer pour HIP et rien à exclure d'`auditwheel`. Avec D3-B, il faudrait ROCm dans `manylinux_2_28` et deux `--exclude` de plus.
  - Windows AMD64 : CUDA seul.
  - **macOS arm64** : nouvelle cible `macosx_11_0_arm64` ou plus récente selon ce que demande le runtime Metal (ensembles de résidence et `os_log` : macOS 15, `rt.cpp:277-279` ; un repli existe pour les versions antérieures). La roue ne contient que `_core` et `_metal`. `delocate` n'a rien à embarquer.
  - `test-skip = "*"` reste (`:19`) : pas de GPU sur les machines de construction. En revanche `golden_dump.py --check` peut devenir le `test-command` de cibuildwheel dès la phase 3, puisqu'il ne lance rien.
- **sdist** : il est construit sous Windows « parce que `setup.py` a besoin d'un toolkit pour s'exécuter » (`python-release.yml:105-106`). Avec `setup.py` conditionnel, il se construit sur ubuntu. `MANIFEST.in` gagne `recursive-include Runtime Backends *.h` et `recursive-include hybridcuda/include *`.
- **Classifiers** (`setup.py:249-259`) : ajouter macOS ; la description « Transcodes Python functions to CUDA kernels » (`:239`) est à revoir avec D4.

### 4.2 CI

- **Sans GPU, à chaque push** (hébergé, ubuntu + macOS + Windows) : construction de `_core`, `tests/run.sh`, `golden_dump.py --check`. Ce job n'existe pas aujourd'hui : `python-release.yml` ne tourne que sur tag ou à la main (`:23-32`).
- **GPU** : la matrice suit `feature-matrix.yml`, qui a déjà les trois runners :
  - CUDA : `[self-hosted, cuda]` avec `--gpus all` (`feature-matrix.yml:55-58`). `python-release.yml:127` utilise encore `ubuntu-gpu` : à aligner.
  - HIP : `[self-hosted, rocm]`, image `rocm/dev-ubuntu-24.04:7.2.4`, `--device /dev/kfd --device /dev/dri` (`feature-matrix.yml:101-104`).
  - Metal : `[self-hosted, macOS, ARM64, metal]`, gardé par `vars.METAL_RUNNER` (`metal.yml:154-156`).
- **Contraintes matérielles connues** : une seule alimentation pour les deux cartes de la machine hybridizer, donc un job GPU à la fois ; le Mac exécute un job à la fois. Les jobs GPU Python doivent être en série et ne pas se déclencher sur chaque push.
- **`gpu-test` de la release** (`python-release.yml:125-151`) : trois jobs au lieu d'un, chacun installant la roue par `pip` dans un environnement vierge, comme aujourd'hui.

### 4.3 Extraction open source

Dépendances au monorepo relevées, et la phase qui les lève :

| Dépendance | Où | Levée en |
|---|---|---|
| Header hors du paquet | `setup.py:150-152`, `CUDAPython.cpp:361-362`, `python-release.yml:39` | 1 |
| Projets Visual Studio pointant hors du paquet | `PythonCAPI.vcxproj:108` | 1 (suppression) |
| README d'architecture un niveau au-dessus | `../README.md` | 9 (il entre dans le dépôt) |
| Workflow de release dans le monorepo, version tirée du tag Hybridizer | `python-release.yml:23-26`, `setup.py:187-193` | 9 (D9 ci-dessous) |
| Export des samples vers `hybridizer-python-samples` | `tools/export_samples.py`, `python-release.yml:168-213` | 9 |
| Runtime Metal C# | `CUDAImports/Hybridizer.Backends.METAL/native/` | 8, par le miroir public MIT |
| `hyb_double` | `Transcoder.Core/hybridizer.metal.h` | 8, après D8 |

Règle à tenir pendant toutes les phases : aucun `#include`, chemin de script ou étape de workflow du paquet ne remonte au-dessus de `PCAPI/`. Elle se vérifie mécaniquement dès la phase 1 : construire depuis une copie de `PCAPI` seule.

Points propres au dépôt public :
- **Runners auto-hébergés** : ne pas les attacher à un dépôt public (un fork pourrait y exécuter du code). Les tests GPU restent déclenchés depuis le dépôt privé, sur un tag ou à la main, contre une révision du dépôt public. C'est déjà la règle pour le Mac (note mémoire « metal-branches-comparison » : « jamais sur samples (public) »).
- **D9, numérotation** : aujourd'hui la version du paquet est celle du tag Hybridizer (`setup.py:187-193`). Un dépôt séparé aura ses propres tags. Garder les numéros alignés ou les découpler : à décider à l'extraction.
- **Historique** : `git subtree split` de `PCAPI/` conserve l'historique, mais y embarque les instantanés d'import et d'éventuels contenus à ne pas publier. À auditer avant ; sinon, partir d'un commit initial.
- `json.hpp` (nlohmann, MIT) est déjà embarqué : rien à faire sinon citer sa licence.

---

## 5. Risques et points non vérifiés

**Risques**

1. **Le cœur du header ne compile pas en MSL**, ou seulement au prix d'une réécriture. C'est le risque principal de Metal ; la phase 7 existe pour le lever avant d'engager la phase 8.
2. **La phase 3 casse CUDA en silence** : fuite, tableau resté verrouillé, ordre de libération. Le destructeur de `Marshaller` (`CUDAPython.cpp:942-956`) et l'ordre « relire la cellule, recopier, démapper, puis lever » (`:2106-2163`) sont le fruit de corrections successives. Garde : stade « leaks » et stade « raise » de `gpu_endtoend.py`, plus un déplacement en commits séparés du remplacement.
3. **HIP sur la RX 9060 XT** : pas de hostcall, donc `printf` et `malloc` device indisponibles. `hipHostRegister` et les pointeurs de fonction n'ont pas été essayés sur ce matériel. Chacun a un repli (refus nommé, mode `copy`), mais la colonne HIP de `coverage.py` peut sortir plus pauvre qu'attendu.
4. **Dérive entre préludes** : trois fichiers qui implémentent les mêmes primitives. Garde : `coverage.py` par cible et les fichiers `golden/<cible>/`.
5. **Performance Metal** : `hyb_double` en mode exact, et `shared()` émulé en mémoire device. Le backend peut être correct et décevant.
6. **Charge de test** : trois matériels, dont deux sur une machine qui n'exécute qu'un job GPU à la fois.
7. **D8** : si HIP et Metal ne peuvent pas être ouverts, l'organisation en modules par backend permet de publier `_core` et `_cuda` seuls. Le plan n'en dépend pas, mais il vaut mieux le savoir avant la phase 6.

**Non vérifié** (aucun de ces points n'a été compilé ou exécuté)

- Que NVRTC produit un PTX identique d'une exécution à l'autre, hypothèse de la garde de la phase 1.
- Que NVRTC résout un `#include` imbriqué entre deux en-têtes fournis en mémoire.
- Tout ce qui concerne hiprtc : macros prédéfinies, présence de `threadIdx` et de `__shared__`, option `printf` tamponné, `hipModuleGetGlobal` sur une variable `__device__`, conflit de typedefs `int64_t`.
- Que ROCm 7 s'installe dans `manylinux_2_28` (ne compte que pour D3-B).
- Le comportement de `asm("trap;")` ou de `__builtin_trap()` sur AMD.
- Que les appels indirects sont refusés par le backend AMD de LLVM.
- En MSL : `#define double`, la conversion entier vers pointeur, les `union` hors des pointés de buffer, les paramètres template-template, le passage d'une structure contenant un pointeur par `setBytes`.
- `newBufferWithBytesNoCopy` sur de la mémoire numpy issue de `malloc`, et deux buffers sans copie sur une même page.
- Le comportement actuel de CUDA quand deux vues se chevauchent partiellement en mode `map` au-delà d'une page : les tests existants (`gpu_endtoend.py:916-917`) couvrent `a[::2]` et `a[1::2]`, pas ce cas.
- Que personne n'utilise encore les `.vcxproj`.
- Les tailles de phase sont des ordres de grandeur tirés de la lecture du code, pas d'un prototype.
