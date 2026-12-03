# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load a module copied from the code before the package rename (it imports protenix.*): while it loads, its protenix.*
imports resolve to the nucleo.* modules, so both copies share one set of classes. A module the release no longer has
(the constraint featurizer, the protein template package) resolves to a stand-in whose every name is None: the copy
loads, and may not call into it."""

import importlib
import importlib.abc
import importlib.util
import sys
import types


class _Removed(types.ModuleType):
    __path__ = []

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return None


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name == "protenix" or name.startswith("protenix."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        name = "nucleo" + spec.name[len("protenix") :]
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name and not name.startswith(f"{e.name}."):
                raise
            return _Removed(spec.name)

    def exec_module(self, module):
        pass


def exec_pre_rename(spec, module):
    """spec.loader.exec_module(module), with protenix.* imports resolved to nucleo.*."""
    finder = _Alias()
    sys.meta_path.insert(0, finder)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.meta_path.remove(finder)
        for k in [k for k in sys.modules if k == "protenix" or k.startswith("protenix.")]:
            del sys.modules[k]
